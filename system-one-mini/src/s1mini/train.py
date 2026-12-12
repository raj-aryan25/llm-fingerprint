"""Fine-tuning, calibration on held-out data, evaluation, and writing the run directory.

Held-out rows are split once more: one part fits the temperatures, the other is what the reported
metrics are computed on, so calibration is never scored on the rows it was fitted to.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from s1mini import calibrate
from s1mini.codec import Codec
from s1mini.config import resolve
from s1mini.data import load_examples, split
from s1mini.decide import Temperatures, compose
from s1mini.model import S1Model
from s1mini.runtime import build, pick_device, read_logits, save_run, sequences_per_state, to_device
from s1mini.schema import Schema
from s1mini.steps import two_step_loss


class QuestionSampler:
    """Which questions a training example reads in pairwise mode.

    Always decision 1 and decision 2 under the true parent. With probability `rate`, also decision
    2 under one wrong parent, whose target is "none of these". With `sampling: model` the wrong
    parent is drawn in proportion to how often the model currently confuses it with the true one,
    so step 2 practises on the mistakes step 1 actually makes.
    """

    def __init__(self, codec: Codec, rate: float, sampling: str, rng: np.random.Generator):
        layout = codec.layout
        self.question_of = layout.question_of_parent
        self.candidates = [a for a in self.question_of if layout.none_offered[a]]
        self.rate, self.sampling, self.rng = float(rate), sampling, rng
        p = layout.schema.n_parents
        self.confusion = np.full((p, p), 1.0 / p)  # running mean of P1 given the true parent

    def questions(self, parent: int) -> list[int]:
        qs = [0]
        if parent in self.question_of:
            qs.append(self.question_of[parent])
        wrong = [a for a in self.candidates if a != parent]
        if wrong and self.rng.random() < self.rate:
            weights = None
            if self.sampling == "model":
                weights = self.confusion[parent, wrong] + 1e-6
                weights = weights / weights.sum()
            qs.append(self.question_of[int(self.rng.choice(wrong, p=weights))])
        return qs

    def update(self, parents: np.ndarray, p1: np.ndarray) -> None:
        for a in np.unique(parents):
            self.confusion[a] = 0.9 * self.confusion[a] + 0.1 * p1[parents == a].mean(0)


def _batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffled batches of similar length, so little is wasted on padding."""
    perm = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(perm), batch_size * 32):
        chunk = perm[i:i + batch_size * 32]
        chunk = chunk[np.argsort(lengths[chunk])]
        out.extend(chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size))
    return [out[i] for i in rng.permutation(len(out))]


def fit(model: S1Model, codec: Codec, ids: list[list[int]], y: np.ndarray, tcfg: dict, rcfg: dict,
        val_ids: list[list[int]] | None = None, val_y: np.ndarray | None = None) -> dict:
    """Train in place. Keeps the epoch with the best held-out balanced accuracy when held-out data is given."""
    schema = codec.layout.schema
    device = next(model.parameters()).device
    epochs, lr = float(tcfg.get("epochs", 3)), float(tcfg.get("lr", 3e-5))
    batch_size, accum = int(tcfg.get("batch_size", 8)), int(tcfg.get("grad_accum", 1))
    rng = np.random.default_rng(int(tcfg.get("seed", 0)))
    y = np.array(y, dtype=np.int64)
    y_t = torch.from_numpy(y).to(device)
    parents = schema.leaf_parent[y]
    lengths = np.asarray([len(x) for x in ids])
    sampler = QuestionSampler(codec, rcfg.get("wrong_parent_rate", 0.25), rcfg.get("wrong_parent_sampling", "model"), rng)
    shuffle = bool(rcfg.get("shuffle_options", True))

    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    opt = torch.optim.AdamW([{"params": encoder_params, "lr": lr},
                             {"params": head_params, "lr": float(tcfg.get("head_lr", lr * 10))}],
                            weight_decay=float(tcfg.get("weight_decay", 0.01)))
    total = max(1, int(math.ceil(len(ids) / batch_size / accum) * epochs))
    warmup = int(total * float(tcfg.get("warmup", 0.06)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warmup, 1) if s < warmup
        else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1)))))
    use_amp = str(device).startswith("cuda") and bool(tcfg.get("amp", True))
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    best = {"score": -1.0, "state": None, "epoch": 0}
    history = []
    step, done = 0, False
    for epoch in range(math.ceil(epochs)):
        model.train()
        batches = _batches(lengths, batch_size, rng)
        bar = tqdm(batches, desc=f"epoch {epoch + 1}", leave=False)
        running: dict[str, float] = {"step1": 0.0, "step2": 0.0, "none": 0.0}
        seen = 0
        opt.zero_grad(set_to_none=True)
        for i, idx in enumerate(bar):
            questions = [sampler.questions(int(parents[j])) for j in idx] if codec.mode == "pairwise" else None
            batch = to_device(codec.collate(ids, idx, questions, rng if shuffle else None), device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                steps = model(batch)
            loss, parts = two_step_loss(steps, y_t[torch.from_numpy(idx).to(device)],
                                        none_weight=float(tcfg.get("none_weight", 0.5)),
                                        smoothing=float(tcfg.get("label_smoothing", 0.0)))
            scaler.scale(loss / accum).backward()
            sampler.update(parents[idx], steps.step1_logp.detach().exp().cpu().numpy())
            for key, value in parts.items():
                running[key] += value
            seen += 1
            if (i + 1) % accum == 0 or i + 1 == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("max_grad_norm", 1.0)))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step >= total:
                    done = True
            if i % 10 == 0:
                bar.set_postfix(loss=f"{loss.item():.3f}")
            if done:
                break
        record = {"epoch": epoch + 1, **{f"loss_{k}": v / max(seen, 1) for k, v in running.items()}}
        if val_ids is not None and len(val_ids):
            logits = read_logits(model, codec, val_ids, batch_size=int(tcfg.get("eval_batch_size", batch_size * 2)))
            score = calibrate.balanced_accuracy(val_y, compose(logits, schema).leaf.argmax(1))
            record["held_out_balanced_accuracy"] = score
            if score > best["score"]:
                best = {"score": score, "epoch": epoch + 1,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(record)
        tqdm.write("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        if done:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {"best_epoch": best["epoch"], "history": history}


def order_flip_rate(model: S1Model, codec: Codec, ids: list[list[int]], schema: Schema, seed: int = 0,
                    batch_size: int = 32) -> float:
    """Share of states whose answer changes when the options are presented in a different order.

    Only the joint reader can be affected. The pairwise reader scores each option alone, and the
    fixed and flat heads never see the options.
    """
    canonical = compose(read_logits(model, codec, ids, batch_size=batch_size), schema).leaf.argmax(1)
    shuffled = compose(read_logits(model, codec, ids, batch_size=batch_size, rng=np.random.default_rng(seed)),
                       schema).leaf.argmax(1)
    return float((canonical != shuffled).mean())


def load_splits(cfg: dict, schema: Schema):
    """(train, calibration, evaluation) frames. Calibration and evaluation are disjoint held-out halves."""
    dcfg = cfg["data"]
    seed = int((cfg.get("train") or {}).get("seed", 0))
    frame = load_examples(resolve(cfg, dcfg["train"]), schema, dcfg.get("columns"))
    if dcfg.get("val"):
        train, held = frame, load_examples(resolve(cfg, dcfg["val"]), schema, dcfg.get("columns"))
    else:
        rest, held_idx = split(frame, float(dcfg.get("val_fraction", 0.2)), seed)
        train, held = frame.iloc[rest].reset_index(drop=True), frame.iloc[held_idx].reset_index(drop=True)
    eval_idx, calib_idx = split(held, float(dcfg.get("calib_fraction", 0.5)), seed + 1)
    return train, held.iloc[calib_idx].reset_index(drop=True), held.iloc[eval_idx].reset_index(drop=True)


def run_training(cfg: dict) -> Path:
    tcfg = dict(cfg.get("train") or {})
    mcfg = cfg["model"]
    rcfg = mcfg.get("reader") or {}
    seed = int(tcfg.get("seed", 0))
    torch.manual_seed(seed)
    schema = Schema.from_yaml(resolve(cfg, cfg["task"]))
    train, calib, held = load_splits(cfg, schema)
    print(f"task {schema.name}: {schema.n_parents} {schema.step1_name} options, {schema.n_leaves} leaves | "
          f"train {len(train)}  calibration {len(calib)}  evaluation {len(held)}")

    device = pick_device(tcfg.get("device"))
    model, codec = build(mcfg, schema, device=device)
    head = mcfg.get("head", "reader")
    print(f"head: {head}" + (f" ({codec.mode})" if head == "reader" else "") + f" | backbone: {mcfg['backbone']} | "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters | device: {device}")

    ids = codec.encode(train["state"])
    calib_ids, held_ids = codec.encode(calib["state"]), codec.encode(held["state"])
    y_calib, y_held = calib["y"].to_numpy(), held["y"].to_numpy()
    t0 = time.time()
    fitted = fit(model, codec, ids, train["y"].to_numpy(), tcfg, rcfg, calib_ids + held_ids,
                 np.concatenate([y_calib, y_held]))
    train_seconds = time.time() - t0

    eval_bs = int(tcfg.get("eval_batch_size", int(tcfg.get("batch_size", 8)) * 2))
    temps = calibrate.fit_temperatures(read_logits(model, codec, calib_ids, batch_size=eval_bs), y_calib, schema, head)
    t0 = time.time()
    logits = read_logits(model, codec, held_ids, batch_size=eval_bs)
    read_seconds = time.time() - t0
    beam = int((cfg.get("decide") or {}).get("beam", 3))
    metrics = {
        "head": head, "reader_mode": codec.mode if head == "reader" else None, "backbone": mcfg["backbone"],
        "uncalibrated": calibrate.evaluate(logits, y_held, schema, Temperatures(), beam),
        "calibrated": calibrate.evaluate(logits, y_held, schema, temps, beam),
        "cost": {"sequences_per_state_exact": sequences_per_state(codec), "train_seconds": round(train_seconds, 1),
                 "eval_seconds_per_state_exact": read_seconds / max(len(held_ids), 1), "device": device},
        "training": fitted,
    }
    if codec.mode == "joint":
        metrics["order_flip_rate"] = order_flip_rate(model, codec, held_ids, schema, seed, eval_bs)

    run_dir = resolve(cfg, cfg.get("output", f"runs/{schema.name}-{head}"))
    save_run(run_dir, cfg, schema, model, codec, temps, metrics)
    print(format_metrics(run_dir.name, metrics))
    print(f"saved {run_dir}")
    return run_dir


def format_metrics(name: str, metrics: dict) -> str:
    cal, raw = metrics["calibrated"], metrics["uncalibrated"]
    t = cal["temperatures"]
    lines = [
        f"[{name}] leaf: balanced_acc={cal['leaf']['balanced_accuracy']:.4f}  acc={cal['leaf']['accuracy']:.4f}  "
        f"nll={cal['leaf']['nll']:.3f}  ece={cal['leaf']['ece']:.3f}  brier={cal['leaf']['brier']:.3f}  "
        f"aurc={cal['leaf']['aurc']:.3f}   (before calibration: nll={raw['leaf']['nll']:.3f}  ece={raw['leaf']['ece']:.3f})",
        f"    decision 1: acc={cal['step1']['accuracy']:.4f}  ece={cal['step1']['ece']:.3f}"
        + (f"   decision 2 given the true parent: acc={cal['step2_given_true_parent']['accuracy']:.4f}"
           if "step2_given_true_parent" in cal else ""),
        "    chains (balanced_acc): " + "  ".join(f"{k}={v['balanced_accuracy']:.4f}" for k, v in cal["chains"].items()),
        f"    temperatures: T1={t['t1']:.2f}  T2={t['t2']:.2f}  T_leaf={t['t_leaf']:.2f}",
    ]
    if "none" in cal:
        lines.append(f"    p(none of these): {cal['none']['mean_prob_under_true_parent']:.2f} under the true parent, "
                     f"{cal['none']['mean_prob_under_wrong_parent']:.2f} under a wrong one")
    if "order_flip_rate" in metrics:
        lines.append(f"    answers that change when options are reordered: {metrics['order_flip_rate']:.1%}")
    return "\n".join(lines)
