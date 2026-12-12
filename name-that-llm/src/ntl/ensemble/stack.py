"""Combining members.

Two combiners over the members' calibrated log-probabilities:
    geo  weighted geometric mean, one weight per member (few parameters, hard to overfit)
    lr   multinomial logistic regression on the concatenated log-probabilities (more flexible)
Both are scored with a second, prompt-grouped cross-validation over the out-of-fold rows, so the
reported stack score is as honest as the members' own.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold

from ntl.models.members import logistic_regression

EPS = 1e-9


def _logp(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probs, EPS, 1.0))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


class GeoBlend:
    """p(y) proportional to prod_i p_i(y)^{w_i}, with w_i >= 0 fitted by NLL."""

    def fit(self, member_probs: list[np.ndarray], y: np.ndarray) -> "GeoBlend":
        logs = np.stack([_logp(p) for p in member_probs])  # [K, N, M]
        rows = np.arange(len(y))

        def loss(raw: np.ndarray) -> float:
            z = np.tensordot(np.exp(raw), logs, axes=1)
            z = z - z.max(1, keepdims=True)
            return float(-(z[rows, y] - np.log(np.exp(z).sum(1))).mean()) + 1e-3 * float((np.exp(raw) ** 2).sum())

        res = minimize(loss, np.zeros(len(member_probs)), method="L-BFGS-B",
                       bounds=[(-6.0, 2.0)] * len(member_probs))
        self.weights = np.exp(res.x)
        return self

    def predict_proba(self, member_probs: list[np.ndarray]) -> np.ndarray:
        logs = np.stack([_logp(p) for p in member_probs])
        return _softmax(np.tensordot(self.weights, logs, axes=1)).astype(np.float32)


class LRStack:
    def __init__(self, C: float = 0.3):
        self.C = C

    def fit(self, member_probs: list[np.ndarray], y: np.ndarray) -> "LRStack":
        self.n_classes = member_probs[0].shape[1]
        self.clf = logistic_regression(self.C, 2000).fit(np.hstack([_logp(p) for p in member_probs]), y)
        return self

    def predict_proba(self, member_probs: list[np.ndarray]) -> np.ndarray:
        p = self.clf.predict_proba(np.hstack([_logp(p) for p in member_probs]))
        out = np.zeros((p.shape[0], self.n_classes), dtype=np.float32)
        out[:, self.clf.classes_] = p
        return out


def make_combiner(kind: str, C: float = 0.3):
    return GeoBlend() if kind == "geo" else LRStack(C)


def cross_fit(kind: str, member_probs: list[np.ndarray], y: np.ndarray, groups: np.ndarray,
              n_splits: int = 5, seed: int = 0, C: float = 0.3) -> np.ndarray:
    """Out-of-fold predictions of the combiner itself (prompt-grouped)."""
    if len(member_probs) == 1:
        return member_probs[0].copy()
    out = np.zeros_like(member_probs[0])
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for trn, val in cv.split(out, y, groups=groups):
        comb = make_combiner(kind, C).fit([p[trn] for p in member_probs], y[trn])
        out[val] = comb.predict_proba([p[val] for p in member_probs])
    return out


def save(path: Path, combiner, members: list[str], kind: str) -> None:
    joblib.dump({"combiner": combiner, "members": members, "kind": kind}, path)


def load(path: Path) -> dict:
    return joblib.load(path)
