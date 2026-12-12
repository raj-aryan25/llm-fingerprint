"""TF-IDF + logistic regression on the same split, scored the same way.

The cheapest possible reference. A System One model that does not beat this is not worth its GPU.
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from s1mini import calibrate
from s1mini.config import resolve
from s1mini.decide import Temperatures
from s1mini.schema import Schema
from s1mini.train import format_metrics, load_splits


def flat_to_logits(leaf_logp: np.ndarray, schema: Schema) -> dict[str, np.ndarray]:
    """Express a flat leaf distribution as two-step scores, so the shared evaluation applies to it."""
    n = leaf_logp.shape[0]
    step2 = np.where(schema.mask[None], leaf_logp[:, None, :], -np.inf)
    peak = step2.max(-1, keepdims=True)
    step1 = (peak + np.log(np.exp(step2 - peak).sum(-1, keepdims=True))).squeeze(-1)  # log-sum-exp per parent
    return {"step1": step1, "step2": step2, "none": np.full((n, schema.n_parents), -np.inf)}


def run_baseline(cfg: dict, C: float = 10.0) -> Path:
    schema = Schema.from_yaml(resolve(cfg, cfg["task"]))
    train, calib, held = load_splits(cfg, schema)
    t0 = time.time()
    views = [TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=2,
                             max_features=300_000),
             TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=2,
                             max_features=200_000)]
    X = sparse.hstack([v.fit_transform(train["state"]) for v in views]).tocsr()
    # scikit-learn 1.10 renamed C to alpha (= 1/C)
    kwargs = {"alpha": 1.0 / C} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": C}
    clf = LogisticRegression(max_iter=3000, **kwargs).fit(X, train["y"].to_numpy())

    def logits_for(frame) -> dict[str, np.ndarray]:
        probs = clf.predict_proba(sparse.hstack([v.transform(frame["state"]) for v in views]).tocsr())
        full = np.full((len(frame), schema.n_leaves), 1e-9)
        full[:, clf.classes_] = probs
        return flat_to_logits(np.log(full / full.sum(1, keepdims=True)), schema)

    temps = calibrate.fit_temperatures(logits_for(calib), calib["y"].to_numpy(), schema, head="flat")
    logits, y = logits_for(held), held["y"].to_numpy()
    metrics = {"head": "tfidf+lr", "reader_mode": None, "backbone": None,
               "uncalibrated": calibrate.evaluate(logits, y, schema, Temperatures()),
               "calibrated": calibrate.evaluate(logits, y, schema, temps),
               "cost": {"sequences_per_state_exact": 0.0, "train_seconds": round(time.time() - t0, 1),
                        "eval_seconds_per_state_exact": None, "device": "cpu"}}
    run_dir = resolve(cfg, f"runs/{schema.name}-baseline")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(format_metrics(run_dir.name, metrics))
    print(f"saved {run_dir / 'metrics.json'}")
    return run_dir
