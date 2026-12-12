"""Evaluation: balanced accuracy (the competition metric) plus the breakdowns that matter here.

The breakdowns answer three questions the leaderboard cannot: is the provider right, how many
errors are siblings inside one provider, and how does accuracy vary with passage length.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ntl.taxonomy import Taxonomy

EPS = 1e-12
LENGTH_BINS = [0, 60, 120, 180, 10_000]


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean per-class recall over the classes present in `y`."""
    y, pred = np.asarray(y), np.asarray(pred)
    recalls = [float((pred[y == k] == k).mean()) for k in np.unique(y)]
    return float(np.mean(recalls))


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0)).mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 confidence."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def report(y: np.ndarray, probs: np.ndarray, tax: Taxonomy, texts: pd.Series | None = None) -> dict:
    y = np.asarray(y)
    pred = probs.argmax(1)
    lp = tax.leaf_provider
    wrong = pred != y
    rep = {
        "n": int(len(y)),
        "balanced_accuracy": balanced_accuracy(y, pred),
        "accuracy": float((pred == y).mean()),
        "provider_accuracy": float((lp[pred] == lp[y]).mean()),
        "within_provider_error_share": float((lp[pred][wrong] == lp[y][wrong]).mean()) if wrong.any() else 0.0,
        "nll": nll(probs, y),
        "ece": ece(probs, y),
        "per_class_recall": {
            tax.models[k]: float((pred[y == k] == k).mean()) for k in np.unique(y)
        },
    }
    if texts is not None:
        words = texts.str.split().str.len().to_numpy()
        buckets = {}
        for lo, hi in zip(LENGTH_BINS[:-1], LENGTH_BINS[1:]):
            sel = (words > lo) & (words <= hi)
            if sel.any():
                label = f"{lo + 1}-{hi}" if hi < 10_000 else f">{lo}"
                buckets[label] = {"n": int(sel.sum()), "accuracy": float((pred[sel] == y[sel]).mean())}
        rep["by_length"] = buckets
    return rep


def two_step_report(y: np.ndarray, steps: dict[str, np.ndarray], tax: Taxonomy) -> dict:
    """The two decisions looked at separately.

    `steps` holds p(provider), p(model | its own provider) and p(none of these | provider).
    Greedy = take the step-1 answer, then the best model inside it. Exact = best product over all
    providers. If the two differ in accuracy, following step 1 blindly is costing something.
    """
    y = np.asarray(y)
    lp, mask = tax.leaf_provider, tax.mask
    p1, cond, none = steps["provider"], steps["cond"], steps["none"]
    y_provider = lp[y]
    step1 = p1.argmax(1)
    greedy = np.where(mask[step1], cond, -1.0).argmax(1)
    exact = (p1[:, lp] * cond).argmax(1)
    rep = {
        "step1_accuracy": float((step1 == y_provider).mean()),
        "step2_accuracy_given_true_provider": float((np.where(mask[y_provider], cond, -1.0).argmax(1) == y).mean()),
        "greedy_balanced_accuracy": balanced_accuracy(y, greedy),
        "exact_balanced_accuracy": balanced_accuracy(y, exact),
        "greedy_differs_from_exact": float((greedy != exact).mean()),
    }
    offered = none.max(0) > 0
    if offered.any():  # a working "none" option is near 0 under the true provider and near 1 under a wrong one
        is_true = np.zeros(none.shape, dtype=bool)
        is_true[np.arange(len(y)), y_provider] = True
        on_true, on_wrong = is_true & offered[None], ~is_true & offered[None]
        rep["none_prob_true_provider"] = float(none[on_true].mean()) if on_true.any() else float("nan")
        rep["none_prob_wrong_provider"] = float(none[on_wrong].mean()) if on_wrong.any() else float("nan")
    return rep


def format_two_step(rep: dict) -> str:
    line = (f"    two-step: step1_acc={rep['step1_accuracy']:.4f}  "
            f"step2_acc|true provider={rep['step2_accuracy_given_true_provider']:.4f}  "
            f"greedy={rep['greedy_balanced_accuracy']:.4f}  exact={rep['exact_balanced_accuracy']:.4f}")
    if "none_prob_wrong_provider" in rep:
        line += (f"  p(none): {rep['none_prob_true_provider']:.2f} under the true provider, "
                 f"{rep['none_prob_wrong_provider']:.2f} under a wrong one")
    return line


def format_report(name: str, rep: dict) -> str:
    lines = [
        f"[{name}] n={rep['n']}  balanced_acc={rep['balanced_accuracy']:.4f}  "
        f"provider_acc={rep['provider_accuracy']:.4f}  "
        f"within-provider errors={rep['within_provider_error_share']:.0%}  "
        f"nll={rep['nll']:.3f}  ece={rep['ece']:.3f}"
    ]
    if "by_length" in rep:
        lines.append(
            "    by words: "
            + "  ".join(f"{k}: {v['accuracy']:.3f} (n={v['n']})" for k, v in rep["by_length"].items())
        )
    worst = sorted(rep["per_class_recall"].items(), key=lambda kv: kv[1])[:4]
    lines.append("    hardest classes: " + "  ".join(f"{k}: {v:.2f}" for k, v in worst))
    if "two_step" in rep:
        lines.append(format_two_step(rep["two_step"]))
    return "\n".join(lines)


def confusion(y: np.ndarray, probs: np.ndarray, tax: Taxonomy) -> pd.DataFrame:
    pred = probs.argmax(1)
    mat = np.zeros((tax.n_models, tax.n_models), dtype=np.int64)
    np.add.at(mat, (np.asarray(y), pred), 1)
    return pd.DataFrame(mat, index=list(tax.models), columns=list(tax.models))
