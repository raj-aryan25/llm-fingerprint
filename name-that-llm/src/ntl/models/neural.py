"""Fine-tuned transformer members, in two pathways that share everything but how options are scored.

    head: fixed   `HierTextClassifier` -- pool hidden states from several depths, optionally fuse the
                  stylometry vector, apply the fixed provider -> model head (`ntl.models.hier`).
    head: reader  `OptionReader` -- write the questions and options into the input and read one
                  score per option (`ntl.models.reader`).

Each pathway can sit on a small encoder that is fully fine-tuned (the System One side) or on a large
decoder with LoRA adapters, optionally cut to its first K blocks (the LLM side). `NeuralTrainer`
runs the same optimisation loop, loss and inference for all four combinations.
"""

from __future__ import annotations

import gc
import math
from typing import Sequence

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from ntl.metrics import balanced_accuracy
from ntl.models.hf import load_tokenizer, pick_device, pick_dtype, prepare_backbone
from ntl.models.hier import HierHead, HierOutput, hier_loss
from ntl.models.reader import OptionReader, ReaderCodec, ReaderSpec, pad_ids
from ntl.taxonomy import Taxonomy


class HierTextClassifier(nn.Module):
    def __init__(self, mcfg: dict, tax: Taxonomy, style_dim: int = 0, device: str | None = None):
        super().__init__()
        self.device_name = pick_device(device or mcfg.get("device"))
        self.backbone, self.layers = prepare_backbone(mcfg, self.device_name)
        hidden = int(self.backbone.config.hidden_size)

        self.pooling = mcfg.get("pooling", "mean")
        feat_dim = hidden * len(self.layers) * (2 if self.pooling == "mean+last" else 1)
        self.norm = nn.LayerNorm(feat_dim)
        style_hidden = int(mcfg.get("style_hidden", 128)) if style_dim else 0
        self.style_proj = (
            nn.Sequential(nn.Linear(style_dim, style_hidden), nn.GELU(), nn.Dropout(0.1)) if style_dim else None
        )
        self.head = HierHead(feat_dim + style_hidden, tax, hidden=int(mcfg.get("head_hidden", 512)),
                             cond_dim=int(mcfg.get("cond_dim", 64)), dropout=float(mcfg.get("dropout", 0.1)),
                             none_option=bool(mcfg.get("none_option", False)),
                             skip_single_child=bool(mcfg.get("skip_single_child", True)))
        for module in (self.norm, self.style_proj, self.head):
            if module is not None:
                module.to(self.device_name)

    def _pool(self, hidden_states: Sequence[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        last_idx = (mask.sum(1) - 1).clamp(min=0)
        rows = torch.arange(mask.shape[0], device=mask.device)
        parts = []
        for layer in self.layers:
            h = hidden_states[layer].float()
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
            if self.pooling == "mean":
                parts.append(mean)
            elif self.pooling == "last":
                parts.append(h[rows, last_idx])
            elif self.pooling == "cls":
                parts.append(h[:, 0])
            else:  # mean+last
                parts.extend([mean, h[rows, last_idx]])
        return torch.cat(parts, dim=-1)

    def forward(self, batch: dict, style: torch.Tensor | None = None) -> HierOutput:
        out = self.backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            output_hidden_states=True)
        feats = self.norm(self._pool(out.hidden_states, batch["attention_mask"]))
        if self.style_proj is not None:
            feats = torch.cat([feats, self.style_proj(style.float())], dim=-1)
        return self.head(feats)


class TextCodec:
    """Fixed-head input: the passage and nothing else."""

    def __init__(self, tok, mcfg: dict):
        self.tok = tok
        self.max_length = int(mcfg.get("max_length", 384))
        self.overhead = 0

    def encode(self, texts: Sequence[str]) -> list[list[int]]:
        return self.tok(list(texts), truncation=True, max_length=self.max_length)["input_ids"]

    def collate(self, ids: list[list[int]], idx: np.ndarray, y: np.ndarray | None = None,
                rng: np.random.Generator | None = None) -> dict:
        input_ids, attention_mask = pad_ids([ids[i] for i in idx], self.tok.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def build_neural(mcfg: dict, tax: Taxonomy, style_dim: int, tok) -> tuple[nn.Module, TextCodec | ReaderCodec]:
    """The model and its input codec for the pathway named by `head`."""
    head = mcfg.get("head", "fixed")
    if head == "fixed":
        return HierTextClassifier(mcfg, tax, style_dim), TextCodec(tok, mcfg)
    if head == "reader":
        if style_dim:
            raise ValueError("the option reader takes text only; remove `style_features` from this member")
        spec = ReaderSpec(tax, mcfg)
        return OptionReader(mcfg, tax, spec), ReaderCodec(tok, spec, mcfg)
    raise ValueError(f"head must be 'fixed' or 'reader', got {head!r}")


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only what training changed: adapters and heads for LoRA, everything for full fine-tuning."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}


def _batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator | None) -> list[np.ndarray]:
    """Length-bucketed batches. With an rng: shuffled for training; without: sorted for inference."""
    if rng is None:
        order = np.argsort(lengths)[::-1]
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    perm = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(perm), batch_size * 32):
        chunk = perm[i:i + batch_size * 32]
        chunk = chunk[np.argsort(lengths[chunk])]
        out.extend(chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size))
    return [out[i] for i in rng.permutation(len(out))]


class NeuralTrainer:
    """Owns tokenisation, the optimisation loop and inference for one neural member."""

    def __init__(self, mcfg: dict, tax: Taxonomy, style_dim: int = 0, seed: int = 0):
        self.mcfg, self.tax, self.seed = mcfg, tax, seed
        torch.manual_seed(seed)
        self.tok = load_tokenizer(mcfg["backbone"])
        self.model, self.codec = build_neural(mcfg, tax, style_dim, self.tok)
        self.device = self.model.device_name
        self.use_amp = self.device.startswith("cuda") and bool(mcfg.get("amp", True))
        self.amp_dtype = pick_dtype("auto", self.device)
        self.mask = torch.from_numpy(tax.mask).to(self.device)
        self.style_mean: np.ndarray | None = None
        self.style_std: np.ndarray | None = None
        self.last_steps: dict[str, np.ndarray] | None = None

    # ---- data ------------------------------------------------------------
    def _batch(self, ids: list[list[int]], idx: np.ndarray, style: np.ndarray | None,
               y: np.ndarray | None = None, rng: np.random.Generator | None = None):
        batch = self.codec.collate(ids, idx, y, rng)
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        s = None
        if style is not None:
            s = torch.from_numpy((style[idx] - self.style_mean) / self.style_std).to(self.device)
        return batch, s

    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp)

    # ---- training ----------------------------------------------------------
    def fit(self, texts: Sequence[str], y: np.ndarray, weight: np.ndarray, val_texts: Sequence[str] | None = None,
            val_y: np.ndarray | None = None, style: np.ndarray | None = None, val_style: np.ndarray | None = None,
            epochs: float | None = None, lr: float | None = None, desc: str = "train") -> dict:
        cfg = self.mcfg
        epochs = float(epochs if epochs is not None else cfg.get("epochs", 3))
        lr = float(lr if lr is not None else cfg.get("lr", 2e-5))
        batch_size, accum = int(cfg.get("batch_size", 16)), int(cfg.get("grad_accum", 1))
        if style is not None and self.style_mean is None:
            self.style_mean = style.mean(0, keepdims=True).astype(np.float32)
            self.style_std = (style.std(0, keepdims=True) + 1e-6).astype(np.float32)

        ids = self.codec.encode(texts)
        lengths = np.asarray([len(x) for x in ids])
        y = np.array(y, dtype=np.int64)  # a private, writable copy
        y_t = torch.from_numpy(y).to(self.device)
        w_t = torch.from_numpy(np.asarray(weight, dtype=np.float32)).to(self.device)

        backbone_params = [p for p in self.model.backbone.parameters() if p.requires_grad]
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in backbone_ids]
        head_lr = float(cfg.get("head_lr", lr * 10 if backbone_params else 1e-3))
        groups = [{"params": backbone_params, "lr": lr}, {"params": head_params, "lr": head_lr}]
        opt = torch.optim.AdamW([g for g in groups if g["params"]],
                                weight_decay=float(cfg.get("weight_decay", 0.01)))
        steps_per_epoch = math.ceil(len(ids) / batch_size / accum)
        total = max(1, int(steps_per_epoch * epochs))
        warmup = int(total * float(cfg.get("warmup", 0.06)))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(warmup, 1) if s < warmup
            else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1)))))
        scaler = torch.amp.GradScaler(enabled=self.use_amp and self.amp_dtype == torch.float16)
        rng = np.random.default_rng(self.seed)
        smoothing = float(cfg.get("label_smoothing", 0.05))
        step2_weight, none_weight = float(cfg.get("step2_weight", 1.0)), float(cfg.get("none_weight", 0.5))

        best = {"score": -1.0, "state": None, "probs": None, "epoch": 0}
        step, done = 0, False
        for epoch in range(math.ceil(epochs)):
            self.model.train()
            batches = _batches(lengths, batch_size, rng)
            bar = tqdm(batches, desc=f"{desc} epoch {epoch + 1}", leave=False)
            opt.zero_grad(set_to_none=True)
            for i, idx in enumerate(bar):
                batch, s = self._batch(ids, idx, style, y[idx], rng)
                with self._autocast():
                    out = self.model(batch, s)
                t_idx = torch.from_numpy(idx).to(self.device)
                loss = hier_loss(out, y_t[t_idx], self.mask, w_t[t_idx], smoothing, step2_weight, none_weight) / accum
                scaler.scale(loss).backward()
                if (i + 1) % accum == 0 or i + 1 == len(batches):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],
                                                   float(cfg.get("max_grad_norm", 1.0)))
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
                    if step >= total:
                        done = True
                        break
                if i % 10 == 0:
                    bar.set_postfix(loss=f"{loss.item() * accum:.3f}")
            if val_texts is not None and len(val_texts):
                probs = self.predict_proba(val_texts, val_style)
                score = balanced_accuracy(val_y, probs.argmax(1))
                tqdm.write(f"    {desc} epoch {epoch + 1}: val balanced_acc={score:.4f}")
                if score > best["score"]:
                    best = {"score": score, "state": trainable_state(self.model), "probs": probs, "epoch": epoch + 1}
            if done:
                break
        if best["state"] is not None:
            self.model.load_state_dict(best["state"], strict=False)
        return best

    # ---- inference ----------------------------------------------------------
    @torch.inference_mode()
    def predict_proba(self, texts: Sequence[str], style: np.ndarray | None = None) -> np.ndarray:
        """[N, n_models] composed probabilities. The two steps behind them are kept in `last_steps`."""
        self.model.eval()
        ids = self.codec.encode(texts)
        lengths = np.asarray([len(x) for x in ids])
        n, tax = len(ids), self.tax
        leaf = np.zeros((n, tax.n_models), dtype=np.float32)
        steps = {"provider": np.zeros((n, tax.n_providers), dtype=np.float32),  # p(provider)
                 "cond": np.zeros((n, tax.n_models), dtype=np.float32),  # p(model | its own provider)
                 "none": np.zeros((n, tax.n_providers), dtype=np.float32)}  # p(none of these | provider)
        batch_size = int(self.mcfg.get("eval_batch_size", self.mcfg.get("batch_size", 16) * 2))
        for idx in _batches(lengths, batch_size, None):
            batch, s = self._batch(ids, idx, style)
            with self._autocast():
                out = self.model(batch, s)
            leaf[idx] = out.leaf_logp.exp().cpu().numpy()
            steps["provider"][idx] = out.provider_logp.exp().cpu().numpy()
            steps["cond"][idx] = out.cond_logp.exp().cpu().numpy()
            if out.none_logp is not None:
                steps["none"][idx] = out.none_logp.exp().cpu().numpy()
        self.last_steps = steps
        return leaf / leaf.sum(1, keepdims=True).clip(min=1e-12)

    # ---- persistence ----------------------------------------------------------
    def state(self) -> dict:
        return {"weights": trainable_state(self.model), "style_mean": self.style_mean, "style_std": self.style_std}

    def load_state(self, state: dict) -> None:
        unknown = set(state["weights"]) - set(self.model.state_dict())
        if unknown:
            raise ValueError(f"saved weights do not fit this member's configuration (head, backbone or LoRA "
                             f"settings changed since training?): {len(unknown)} unknown tensors, e.g. "
                             f"{sorted(unknown)[0]}")
        self.model.load_state_dict(state["weights"], strict=False)
        self.style_mean, self.style_std = state.get("style_mean"), state.get("style_std")

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
