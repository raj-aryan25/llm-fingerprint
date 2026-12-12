"""Building a model from a config, reading option scores, and saving or loading a run directory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from s1mini.codec import Codec, Layout
from s1mini.decide import Temperatures, consider, softmax
from s1mini.model import S1Model
from s1mini.schema import Schema


def pick_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def build(mcfg: dict, schema: Schema, source: str | Path | None = None, device: str = "cpu") -> tuple[S1Model, Codec]:
    """Model and codec for a `model:` config section. `source` overrides where the encoder is loaded from."""
    from transformers import AutoModel, AutoTokenizer

    source = str(source or mcfg["backbone"])
    head = mcfg.get("head", "reader")
    rcfg = mcfg.get("reader") or {}
    reader = head == "reader"
    layout = Layout(schema, none_option=reader and bool(rcfg.get("none_option", True)),
                    skip_single_child=bool(rcfg.get("skip_single_child", True)))
    codec = Codec(AutoTokenizer.from_pretrained(source), layout, rcfg.get("mode", "pairwise") if reader else "plain",
                  int(mcfg.get("max_state_tokens", 384)))
    model = S1Model(AutoModel.from_pretrained(source), schema, layout, head,
                    scorer_hidden=int(rcfg.get("scorer_hidden", 256)), parent_dim=int(mcfg.get("parent_dim", 32)),
                    dropout=float(mcfg.get("dropout", 0.1)), max_rows=int(rcfg.get("max_rows", 128)))
    return model.to(device), codec


def to_device(batch: dict, device: str) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.inference_mode()
def read_logits(model: S1Model, codec: Codec, ids: list[list[int]], questions: list[list[int]] | None = None,
                batch_size: int = 32, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
    """Raw scores for every state: `step1` [N,P], `step2` [N,P,L], `none` [N,P].

    questions  pairwise reader only: which questions to read per state. Decision-2 scores of
               parents that were not read stay at a neutral default and must not be used.
    rng        joint reader only: read with shuffled option order (for the order-sensitivity check).
    """
    model.eval()
    device = next(model.parameters()).device
    schema = codec.layout.schema
    n = len(ids)
    out = {"step1": np.zeros((n, schema.n_parents), dtype=np.float32),
           "step2": np.broadcast_to(np.where(schema.mask, 0.0, -np.inf).astype(np.float32),
                                    (n, schema.n_parents, schema.n_leaves)).copy(),
           "none": np.full((n, schema.n_parents), -np.inf, dtype=np.float32)}
    todo = [i for i in range(n) if questions is None or len(questions[i])]
    todo.sort(key=lambda i: -len(ids[i]))
    for start in range(0, len(todo), batch_size):
        idx = todo[start:start + batch_size]
        batch = codec.collate(ids, idx, None if questions is None else [questions[i] for i in idx], rng)
        steps = model(to_device(batch, device))
        out["step1"][idx] = steps.step1_logits.float().cpu().numpy()
        out["step2"][idx] = steps.step2_logits.float().cpu().numpy()
        if steps.none_logits is not None:
            out["none"][idx] = steps.none_logits.float().cpu().numpy()
    return out


def read(model: S1Model, codec: Codec, ids: list[list[int]], chain: str = "exact", beam: int = 3,
         batch_size: int = 32) -> dict[str, np.ndarray]:
    """Scores needed for a chain, reading as little as that chain allows.

    Only the pairwise reader can save work: it reads decision 1 first and then decision 2 just for
    the parents the chain keeps. Every other layout gets all scores from its single pass.
    """
    if codec.mode != "pairwise" or chain == "exact":
        return read_logits(model, codec, ids, None, batch_size)
    first = read_logits(model, codec, ids, [[0]] * len(ids), batch_size)
    keep = consider(softmax(first["step1"].astype(np.float64)), chain, beam)
    question_of = codec.layout.question_of_parent
    questions = [[question_of[int(a)] for a in np.flatnonzero(row) if int(a) in question_of] for row in keep]
    second = read_logits(model, codec, ids, questions, batch_size)
    second["step1"] = first["step1"]
    return second


def sequences_per_state(codec: Codec, chain: str = "exact", beam: int = 3) -> float | None:
    """Encoder passes one state costs. None when it depends on the state (pairwise, greedy or beam)."""
    if codec.mode != "pairwise":
        return 1.0
    return float(codec.layout.n_slots) if chain == "exact" else None


# ---- run directories -------------------------------------------------------------
def save_run(run_dir: Path, cfg: dict, schema: Schema, model: S1Model, codec: Codec, temps: Temperatures,
             metrics: dict) -> None:
    """A run directory is self-contained: encoder weights, tokenizer, head, schema, config, calibration."""
    run_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(run_dir / "encoder")
    codec.tok.save_pretrained(run_dir / "encoder")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("encoder.")},
               run_dir / "head.pt")
    (run_dir / "schema.yaml").write_text(yaml.safe_dump(schema.to_dict(), sort_keys=False))
    (run_dir / "config.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k != "root"}, sort_keys=False))
    (run_dir / "calibration.json").write_text(json.dumps({"t1": temps.t1, "t2": temps.t2, "t_leaf": temps.t_leaf}, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


def load_run(run_dir: str | Path, device: str | None = None) -> tuple[S1Model, Codec, Schema, Temperatures, dict]:
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    schema = Schema.from_dict(yaml.safe_load((run_dir / "schema.yaml").read_text()))
    model, codec = build(cfg["model"], schema, source=run_dir / "encoder", device=pick_device(device))
    state = torch.load(run_dir / "head.pt", map_location="cpu", weights_only=True)
    expected = {k for k in model.state_dict() if not k.startswith("encoder.")}
    if set(state) != expected:
        raise ValueError(f"{run_dir / 'head.pt'} does not match the head described by config.yaml")
    model.load_state_dict(state, strict=False)
    temps = Temperatures(**json.loads((run_dir / "calibration.json").read_text()))
    return model.eval(), codec, schema, temps, cfg
