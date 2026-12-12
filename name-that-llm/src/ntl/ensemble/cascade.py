"""System One first, LLM only when needed.

The fast tier (n-grams, stylometry, the small encoder) answers every passage and reports a
calibrated confidence. Passages it is unsure about are escalated to the slow tier (the fine-tuned
LLM), where the full ensemble decides. The threshold trades accuracy against how many passages
pay for the expensive model.

A confidence gate is only worth having if it picks better passages to escalate than chance would.
`curve` therefore reports, at every operating point, the score obtained by escalating the same
number of passages at random. If the gap is near zero, the gate is not doing anything and a plain
"send everything" or "send nothing" policy is the honest choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ntl.metrics import balanced_accuracy
from ntl.taxonomy import Taxonomy

CONFIDENCE_KINDS = ("max_prob", "margin", "entropy", "sibling_margin")


def confidence(probs: np.ndarray, kind: str = "max_prob", tax: Taxonomy | None = None) -> np.ndarray:
    """Confidence in [0, 1] of each row's top prediction.

    sibling_margin  low when the top probability is low, or when the two leading models belong to
                    the same provider and are close. That second case is where most errors sit,
                    and it is the one the LLM tier is best placed to settle.
    """
    if kind == "max_prob":
        return probs.max(1)
    if kind == "margin":
        top2 = np.sort(probs, axis=1)[:, -2:]
        return top2[:, 1] - top2[:, 0]
    if kind == "entropy":
        h = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(1)
        return 1.0 - h / np.log(probs.shape[1])
    if kind == "sibling_margin":
        if tax is None:
            raise ValueError("sibling_margin confidence needs the taxonomy")
        order = np.argsort(probs, axis=1)
        top, second = order[:, -1], order[:, -2]
        rows = np.arange(len(probs))
        same_provider = tax.leaf_provider[top] == tax.leaf_provider[second]
        margin = probs[rows, top] - probs[rows, second]
        return np.minimum(probs[rows, top], np.where(same_provider, margin, 1.0))
    raise ValueError(f"unknown confidence kind {kind!r}; choose from {CONFIDENCE_KINDS}")


def combine(fast: np.ndarray, full: np.ndarray, threshold: float, kind: str,
            tax: Taxonomy | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rows whose fast-tier confidence is below `threshold` take the full-ensemble prediction."""
    escalate = confidence(fast, kind, tax) < threshold
    return np.where(escalate[:, None], full, fast), escalate


def curve(fast: np.ndarray, full: np.ndarray, y: np.ndarray, kind: str = "max_prob", n_points: int = 41,
          tax: Taxonomy | None = None, n_random: int = 20, seed: int = 0) -> pd.DataFrame:
    """Balanced accuracy as a function of the share of passages escalated, with a random control."""
    conf = confidence(fast, kind, tax)
    fast_pred, full_pred = fast.argmax(1), full.argmax(1)
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for q in np.linspace(0.0, 1.0, n_points):
        threshold = 0.0 if q == 0.0 else float(np.quantile(conf, q)) if q < 1.0 else float("inf")
        escalate = conf < threshold
        k = int(escalate.sum())
        score = balanced_accuracy(y, np.where(escalate, full_pred, fast_pred))
        random_scores = []
        for _ in range(n_random if 0 < k < n else 1):
            pick = np.zeros(n, dtype=bool)
            pick[rng.choice(n, size=k, replace=False)] = True
            random_scores.append(balanced_accuracy(y, np.where(pick, full_pred, fast_pred)))
        random_score = float(np.mean(random_scores))
        rows.append({
            "threshold": threshold, "escalated": k / n, "balanced_accuracy": score,
            "balanced_accuracy_random": random_score, "gain_over_random": score - random_score,
            "accuracy_kept_fast": float((fast_pred == y)[~escalate].mean()) if (~escalate).any() else float("nan"),
        })
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, max_escalation: float | None = None, tolerance: float = 0.003) -> dict:
    """Cheapest operating point within `tolerance` of the best reachable balanced accuracy."""
    ok = table if max_escalation is None else table[table["escalated"] <= max_escalation + 1e-9]
    best = ok["balanced_accuracy"].max()
    pick = ok[ok["balanced_accuracy"] >= best - tolerance].sort_values("escalated").iloc[0]
    out = {k: float(v) for k, v in pick.items()}
    out["mean_gain_over_random"] = float(table["gain_over_random"].mean())
    return out


def typed_decisions(probs: np.ndarray, tax: Taxonomy, ids, escalated: np.ndarray | None = None) -> pd.DataFrame:
    """The two-step decision for each passage as typed values with probabilities.

    step 1  provider and p(provider)
    step 2  model inside that provider, p(model | provider) and the joint p(model)
    The greedy two-step answer can differ from the top joint answer; both are reported.
    """
    provider_probs = tax.provider_probs(probs)
    provider = provider_probs.argmax(1)
    rows = np.arange(len(probs))
    within = np.where(tax.mask[provider], probs, 0.0)
    leaf = within.argmax(1)
    p_provider = provider_probs[rows, provider]
    out = pd.DataFrame({
        "id": list(ids),
        "provider": [tax.providers[p] for p in provider],
        "p_provider": p_provider,
        "model": tax.decode(leaf),
        "p_model_given_provider": within[rows, leaf] / np.clip(p_provider, 1e-12, None),
        "p_model": probs[rows, leaf],
        "top_joint_model": tax.decode(probs.argmax(1)),
        "confidence": probs.max(1),
    })
    if escalated is not None:
        out["escalated_to_llm"] = escalated
    return out
