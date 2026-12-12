"""Calibration and evaluation of the two-step decision.

Temperatures are fitted on held-out data, never on the training rows, and never reused across
datasets: a temperature that calibrates one distribution of inputs says little about another.

    T1      decision 1, on held-out decision-1 NLL
    T2      decision 2, on NLL under the true parent and, when "none of these" is offered, also
            under the wrongly predicted parent with "none" as the target
    T_leaf  the composed leaf distribution, because two calibrated steps do not guarantee a
            calibrated product
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from s1mini.decide import CHAINS, Temperatures, compose
from s1mini.schema import Schema

EPS = 1e-12


# ---- metrics -------------------------------------------------------------------
def accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float((np.asarray(pred) == np.asarray(y)).mean())


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean per-class recall over the classes present in `y`."""
    y, pred = np.asarray(y), np.asarray(pred)
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0)).mean())


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean squared distance to the one-hot answer (0 is perfect, 2 the worst)."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((probs - onehot) ** 2).sum(1).mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 confidence, equal-width bins."""
    conf, correct = probs.max(1), (probs.argmax(1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def aurc(probs: np.ndarray, y: np.ndarray) -> float:
    """Area under the risk-coverage curve: error rate averaged over every confidence cut-off.

    Lower is better. It rewards a model whose confident answers are the correct ones, which is
    what a confidence threshold for escalation or abstention relies on.
    """
    order = np.argsort(-probs.max(1), kind="stable")
    wrong = (probs.argmax(1) != y)[order].astype(np.float64)
    return float((np.cumsum(wrong) / np.arange(1, len(y) + 1)).mean())


def summary(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    return {"accuracy": accuracy(y, pred), "balanced_accuracy": balanced_accuracy(y, pred), "nll": nll(probs, y),
            "ece": ece(probs, y), "brier": brier(probs, y), "aurc": aurc(probs, y)}


# ---- temperatures ----------------------------------------------------------------
def _fit(loss) -> float:
    return float(np.exp(minimize_scalar(lambda log_t: loss(float(np.exp(log_t))), bounds=(-2.5, 2.5),
                                        method="bounded").x))


def fit_temperatures(logits: dict[str, np.ndarray], y: np.ndarray, schema: Schema, head: str = "reader") -> Temperatures:
    """Fit T1, T2 and T_leaf on held-out scores. The flat head has one softmax, so only T_leaf applies."""
    y = np.asarray(y)
    lp = schema.leaf_parent
    y_parent = lp[y]
    rows = np.arange(len(y))
    t1 = t2 = 1.0
    if head != "flat":
        z1 = logits["step1"].astype(np.float64)
        t1 = _fit(lambda t: float(-log_softmax(z1 / t, axis=1)[rows, y_parent].mean()))

        both = np.concatenate([logits["step2"], logits["none"][..., None]], axis=-1).astype(np.float64)
        predicted = z1.argmax(1)
        to_none = (predicted != y_parent) & np.isfinite(logits["none"][rows, predicted])
        n_terms = len(y) + int(to_none.sum())

        def step2_nll(t: float) -> float:
            logp = log_softmax(both / t, axis=-1)
            total = -logp[rows, y_parent, y].sum()
            total -= logp[rows[to_none], predicted[to_none], -1].sum()
            return float(total / n_terms)

        t2 = _fit(step2_nll)

    with np.errstate(divide="ignore"):
        log_joint = np.log(compose(logits, schema, Temperatures(t1, t2, 1.0)).joint)
    t_leaf = _fit(lambda t: float(-log_softmax(log_joint / t, axis=1)[rows, y].mean()))
    return Temperatures(t1, t2, t_leaf)


# ---- evaluation ------------------------------------------------------------------
def evaluate(logits: dict[str, np.ndarray], y: np.ndarray, schema: Schema, temps: Temperatures = Temperatures(),
             beam: int = 3) -> dict:
    """Everything worth knowing about one set of held-out scores.

    decision 1 and decision 2 are scored separately, then the composed answer under each chain.
    """
    y = np.asarray(y)
    lp, mask = schema.leaf_parent, schema.mask
    y_parent = lp[y]
    rows = np.arange(len(y))
    exact = compose(logits, schema, temps, "exact")

    out: dict = {"n": int(len(y)), "temperatures": {"t1": temps.t1, "t2": temps.t2, "t_leaf": temps.t_leaf},
                 "step1": summary(exact.p1, y_parent), "leaf": summary(exact.leaf, y)}

    # decision 2 on its own: given the true parent, how often is the right option on top?
    has_choice = mask.sum(1)[y_parent] > 1
    if has_choice.any():
        under_true = exact.p2[rows, y_parent]  # [N, L], zero outside the true parent's options
        out["step2_given_true_parent"] = {
            "n": int(has_choice.sum()),
            "accuracy": accuracy(y[has_choice], under_true[has_choice].argmax(1)),
            "nll": float(-np.log(np.clip(under_true[rows, y][has_choice], EPS, 1.0)).mean()),
        }

    offered = np.isfinite(logits["none"]).any(0)
    if offered.any():  # a working "none" option is near 0 under the true parent and near 1 under a wrong one
        is_true = np.zeros(exact.p_none.shape, dtype=bool)
        is_true[rows, y_parent] = True
        on_true, on_wrong = is_true & offered[None], ~is_true & offered[None]
        out["none"] = {
            "mean_prob_under_true_parent": float(exact.p_none[on_true].mean()) if on_true.any() else float("nan"),
            "mean_prob_under_wrong_parent": float(exact.p_none[on_wrong].mean()) if on_wrong.any() else float("nan"),
        }

    out["chains"] = {}
    for chain in CHAINS:
        pred = compose(logits, schema, temps, chain, beam).leaf.argmax(1)
        out["chains"][chain] = {"accuracy": accuracy(y, pred), "balanced_accuracy": balanced_accuracy(y, pred)}
    return out
