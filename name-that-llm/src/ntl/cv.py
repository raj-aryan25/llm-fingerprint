"""Prompt-grouped cross-validation.

Test passages answer prompts that never appear in train, so validation folds must hold out
whole prompts. Random folds leak topic and give misleading scores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_folds(train: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Return a fold id per train row, stratified by label and grouped by prompt_id."""
    n_groups = train["prompt_id"].nunique()
    if n_groups < n_splits:
        raise ValueError(f"only {n_groups} prompts for {n_splits} folds")
    folds = np.full(len(train), -1, dtype=np.int64)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(cv.split(train, train["y"], groups=train["prompt_id"])):
        folds[val] = k
    assert (folds >= 0).all()
    return folds


def load_or_make_folds(train: pd.DataFrame, path: Path, n_splits: int, seed: int) -> np.ndarray:
    """Folds are written once and reused, so every member's out-of-fold rows line up."""
    if path.exists():
        saved = pd.read_csv(path, dtype={"id": str})
        if len(saved) == len(train) and (saved["id"].to_numpy() == train["id"].astype(str).to_numpy()).all():
            if saved["fold"].nunique() == n_splits:
                return saved["fold"].to_numpy()
    folds = make_folds(train, n_splits, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": train["id"].astype(str), "fold": folds}).to_csv(path, index=False)
    return folds


def iter_folds(folds: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    for k in sorted(np.unique(folds)):
        yield int(k), np.flatnonzero(folds != k), np.flatnonzero(folds == k)
