"""Training orchestration: grouped folds, out-of-fold predictions, fold models, test predictions.

Every member writes to `<artifacts>/members/<name>/`:
    oof.npy        [n_train, n_models] out-of-fold probabilities (held-out prompts only)
    oof_steps.npz  neural members only: the two decisions behind oof.npy (provider, cond, none)
    test.npy       [n_test, n_models] mean of the fold models' test probabilities
    fold<k>/       the fitted fold model, reused by `predict`
    meta.json      scores and the calibration temperature
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from ntl import metrics
from ntl.config import Cfg, resolve
from ntl.cv import iter_folds, load_or_make_folds
from ntl.data import load_pool, load_test, load_train
from ntl.features.store import FeatureStore
from ntl.models.hf import set_model_map
from ntl.models.members import NeuralMember, build_member
from ntl.taxonomy import Taxonomy


class Run:
    """Everything a command needs: config, taxonomy, frames, folds, the feature cache."""

    def __init__(self, cfg: Cfg, need_train: bool = True, test_path: str | None = None):
        self.cfg = cfg
        self.seed = int(cfg.get("seed", 42))
        self.artifacts = resolve(cfg, cfg.paths.artifacts)
        self.artifacts.mkdir(parents=True, exist_ok=True)
        set_model_map(cfg.get("model_map"))
        tax_path = cfg.paths.get("taxonomy")
        self.train = self.pool = self.folds = None

        if need_train:
            raw = pd.read_csv(resolve(cfg, cfg.paths.train), usecols=["model"])
            self.tax = Taxonomy.from_yaml(resolve(cfg, tax_path)) if tax_path else Taxonomy.infer(raw["model"])
            self.train = load_train(resolve(cfg, cfg.paths.train), self.tax)
            max_prompts = cfg.get_path("debug.max_prompts")
            if max_prompts:  # quick wiring checks on a slice of the real data
                prompts = pd.Series(sorted(self.train["prompt_id"].unique()))
                keep = set(prompts.sample(min(int(max_prompts), len(prompts)), random_state=self.seed))
                self.train = self.train[self.train["prompt_id"].isin(keep)].reset_index(drop=True)
            (self.artifacts / "taxonomy.json").write_text(json.dumps(self.tax.to_dict(), indent=2))
        else:  # inference: the taxonomy saved at training time is the source of truth
            self.tax = Taxonomy.from_dict(json.loads((self.artifacts / "taxonomy.json").read_text()))

        test_path = test_path or cfg.paths.get("test")
        self.test = load_test(resolve(cfg, test_path)) if test_path and resolve(cfg, test_path).exists() else None

        if need_train:
            pcfg = cfg.get("pool", {}) or {}
            exclude = list(self.train["text"]) + (list(self.test["text"]) if self.test is not None else [])
            self.pool = load_pool(
                [resolve(cfg, p) for p in (cfg.paths.get("pool") or [])], self.tax, exclude_texts=exclude,
                weight=float(pcfg.get("weight", 0.85)), max_per_label=pcfg.get("max_per_label"),
                min_words=int(pcfg.get("min_words", 25)), max_words=int(pcfg.get("max_words", 400)),
                query=pcfg.get("query"), seed=self.seed,
            )
            self.folds = load_or_make_folds(self.train, self.artifacts / "folds.csv",
                                            int(cfg.cv.n_splits), int(cfg.cv.get("seed", self.seed)))
        cache = cfg.paths.get("cache")  # set it when the artifacts directory is read-only (Kaggle inputs)
        self.store = FeatureStore(cfg, resolve(cfg, cache) if cache else self.artifacts / "features")

    def member_dir(self, name: str) -> Path:
        path = self.artifacts / "members" / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def member_names(self, only: list[str] | None = None) -> list[str]:
        names = list(self.cfg.members.keys())
        if only:
            unknown = set(only) - set(names)
            if unknown:
                raise ValueError(f"unknown members: {sorted(unknown)}; configured: {names}")
            names = [n for n in names if n in only]
        return names


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    """Single temperature that minimises NLL of p^(1/T) on held-out predictions."""
    logp = np.log(np.clip(probs, 1e-12, 1.0))

    def loss(log_t: float) -> float:
        z = logp / np.exp(log_t)
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        return float(-(z[np.arange(len(y)), y] - lse).mean())

    return float(np.exp(minimize_scalar(loss, bounds=(-2.5, 2.5), method="bounded").x))


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(probs, 1e-12, 1.0)) / t
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def _pretrain(run: Run, name: str, mcfg: dict) -> dict | None:
    """Stage 1 for neural members: one pass over the external pool, shared by every fold.

    Pool prompts are disjoint from train prompts, so sharing this stage across folds does not leak.
    """
    pre = mcfg.get("pretrain")
    if not pre or run.pool is None or len(run.pool) == 0:
        return None
    member = build_member(name, mcfg, run.tax, run.store, run.seed)
    assert isinstance(member, NeuralMember)
    print(f"  [{name}] pre-training on {len(run.pool)} pool passages")
    member.fit(run.pool, run.train, epochs=pre.get("epochs", 1), lr=pre.get("lr"), desc=f"{name} pretrain")
    state = member.state()
    print(f"  [{name}] pool-only model: balanced_acc on train = {member.best['score']:.4f}")
    member.close()
    return state


def train_member(run: Run, name: str) -> dict:
    mcfg = run.cfg.members[name]
    out_dir = run.member_dir(name)
    tax, train, test = run.tax, run.train, run.test
    oof = np.zeros((len(train), tax.n_models), dtype=np.float32)
    oof_steps: dict[str, np.ndarray] = {}
    test_pred = np.zeros((0 if test is None else len(test), tax.n_models), dtype=np.float32)
    t0 = time.time()
    print(f"== member {name} ({mcfg['type']}) ==")

    init = _pretrain(run, name, mcfg) if mcfg["type"] == "neural" else None
    pool_fraction = float(mcfg.get("finetune_pool_fraction", 0.0 if init is not None else 1.0))
    pool = run.pool
    if pool is not None and len(pool) and pool_fraction < 1.0:
        pool = pool.sample(frac=pool_fraction, random_state=run.seed)

    n_folds = 0
    for k, trn, val in iter_folds(run.folds):
        fit_df = train.iloc[trn]
        if pool is not None and len(pool):
            fit_df = pd.concat([fit_df, pool], ignore_index=True)
        val_df = train.iloc[val]
        member = build_member(name, mcfg, tax, run.store, run.seed + k)
        member.fit(fit_df, val_df, init=init)
        oof[val] = member.predict_proba(val_df)
        for key, part in (getattr(member, "last_steps", None) or {}).items():
            oof_steps.setdefault(key, np.zeros((len(train),) + part.shape[1:], dtype=np.float32))[val] = part
        if len(test_pred):
            test_pred += member.predict_proba(test)
        fold_dir = out_dir / f"fold{k}"
        fold_dir.mkdir(exist_ok=True)
        member.save(fold_dir)
        member.close()
        n_folds += 1
        print(f"  fold {k}: balanced_acc={metrics.balanced_accuracy(val_df['y'].to_numpy(), oof[val].argmax(1)):.4f}"
              f"  (fit rows: {len(fit_df)})")
    test_pred /= max(n_folds, 1)

    y = train["y"].to_numpy()
    temperature = fit_temperature(oof, y)
    rep = metrics.report(y, apply_temperature(oof, temperature), tax, train["text"])
    np.save(out_dir / "oof.npy", oof)
    np.save(out_dir / "test.npy", test_pred)
    if oof_steps:
        np.savez(out_dir / "oof_steps.npz", **oof_steps)
        rep["two_step"] = metrics.two_step_report(y, oof_steps, tax)
    neural = mcfg["type"] == "neural"
    meta = {"name": name, "type": mcfg["type"], "tier": mcfg.get("tier", "fast"),
            "head": mcfg.get("head", "fixed") if neural else None,
            "reader_mode": (mcfg.get("reader") or {}).get("mode", "joint") if mcfg.get("head") == "reader" else None,
            "backbone": mcfg.get("backbone") if neural else None, "temperature": temperature,
            "n_folds": n_folds, "seconds": round(time.time() - t0, 1), "report": rep}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(metrics.format_report(name, rep))
    return meta


def load_member_outputs(run: Run, name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Calibrated out-of-fold and test probabilities of a trained member."""
    out_dir = run.member_dir(name)
    if not (out_dir / "oof.npy").exists():
        raise FileNotFoundError(f"member {name!r} has not been trained (no {out_dir / 'oof.npy'})")
    meta = json.loads((out_dir / "meta.json").read_text())
    t = meta["temperature"]
    test = np.load(out_dir / "test.npy")
    return apply_temperature(np.load(out_dir / "oof.npy"), t), apply_temperature(test, t) if len(test) else test, meta


def predict_member(run: Run, name: str, df: pd.DataFrame) -> np.ndarray:
    """Apply a member's saved fold models to new passages and average them."""
    mcfg = run.cfg.members[name]
    out_dir = run.member_dir(name)
    meta = json.loads((out_dir / "meta.json").read_text())
    fold_dirs = sorted(out_dir.glob("fold*"))
    keep = mcfg.get("predict_folds")
    if keep is not None:
        fold_dirs = [d for d in fold_dirs if int(d.name[4:]) in set(keep)]
    probs = np.zeros((len(df), run.tax.n_models), dtype=np.float32)
    if len(df) == 0:
        return probs
    for fold_dir in fold_dirs:
        member = build_member(name, mcfg, run.tax, run.store, run.seed)
        member.load(fold_dir)
        probs += member.predict_proba(df)
        member.close()
    return apply_temperature(probs / len(fold_dirs), meta["temperature"])
