"""Loading labelled states and splitting them without leaking groups.

A data file is a table (csv, parquet or jsonl) with one row per example:
    state   the text the decision is about
    step2   the decision-2 answer
    step1   the decision-1 answer (optional when decision-2 names are unique across parents)
    group   optional; rows sharing a group are never split between training and held-out data
Column names are mapped in the config (`data.columns`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from s1mini.schema import Schema


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".jsonl", ".json"}:
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    return pd.read_csv(path)


def load_examples(path: str | Path, schema: Schema, columns: dict | None = None) -> pd.DataFrame:
    """Returns a frame with `state`, `y` (leaf index) and `group` (None when the data has no groups)."""
    columns = {"state": "state", "step2": "step2", "step1": None, "group": None, **(columns or {})}
    df = read_table(path)
    for role in ("state", "step2"):
        if columns[role] not in df.columns:
            raise ValueError(f"{path}: no column {columns[role]!r} for `{role}` (found: {list(df.columns)})")
    step1 = df[columns["step1"]].astype(str) if columns["step1"] else None
    out = pd.DataFrame({"state": df[columns["state"]].astype(str).to_numpy(),
                        "y": schema.encode(df[columns["step2"]].astype(str), step1)})
    out["group"] = df[columns["group"]].astype(str).to_numpy() if columns["group"] else None
    return out


def split(df: pd.DataFrame, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(rest, held) row indices with about `fraction` of the rows held out.

    With groups, whole groups go to one side. Without, the split is stratified by leaf when every
    leaf has at least two rows.
    """
    n = len(df)
    if not 0.0 < fraction < 1.0:
        raise ValueError("the held-out fraction must be strictly between 0 and 1")
    if df["group"].notna().all() and df["group"].nunique() >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        rest, held = next(splitter.split(np.zeros(n), groups=df["group"]))
    elif df["y"].value_counts().min() >= 2 and int(round(n * fraction)) >= df["y"].nunique():
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        rest, held = next(splitter.split(np.zeros(n), df["y"]))
    else:
        perm = np.random.default_rng(seed).permutation(n)
        k = max(1, int(round(n * fraction)))
        rest, held = perm[k:], perm[:k]
    return np.sort(rest), np.sort(held)
