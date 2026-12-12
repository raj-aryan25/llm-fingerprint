"""Loading the competition files and any external pool of extra passages.

Schema (Kaggle "Name That LLM"):
    train.csv  id, prompt_id, text, model
    test.csv   id, text
A pool file needs at least `text` and `model`; `prompt_id` and provenance columns are optional.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ntl.taxonomy import Taxonomy

_BOLD_WRAPPER = re.compile(r"^\*\*(?P<body>[^*].*[^*])\*\*$", re.S)
_WS = re.compile(r"\s+")


def light_clean(text: str) -> str:
    """The only cleanup applied anywhere: mirror the host's formatting cleanup.

    Character-level detail (quote style, dashes, spacing) is signal, so nothing else is touched.
    """
    text = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    m = _BOLD_WRAPPER.match(text)
    if m and "**" not in m.group("body"):
        text = m.group("body").strip()
    return text


def text_key(text: str) -> str:
    """Whitespace- and case-insensitive fingerprint used for de-duplication."""
    return hashlib.sha1(_WS.sub(" ", text).strip().lower().encode("utf-8")).hexdigest()


def n_words(texts: pd.Series) -> np.ndarray:
    return texts.str.split().str.len().to_numpy()


def _read(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".jsonl", ".json"}:
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    return pd.read_csv(path)


def _attach_labels(df: pd.DataFrame, tax: Taxonomy) -> pd.DataFrame:
    df["y"] = tax.encode(df["model"])
    df["y_provider"] = tax.leaf_provider[df["y"].to_numpy()]
    return df


def load_train(path: str | Path, tax: Taxonomy) -> pd.DataFrame:
    df = _read(path)
    missing = {"id", "prompt_id", "text", "model"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df = df[["id", "prompt_id", "text", "model"]].copy()
    df["text"] = df["text"].map(light_clean)
    df["prompt_id"] = df["prompt_id"].astype(str)
    df["source"] = "train"
    df["weight"] = 1.0
    return _attach_labels(df, tax).reset_index(drop=True)


def load_test(path: str | Path) -> pd.DataFrame:
    df = _read(path)
    missing = {"id", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df = df[["id", "text"]].copy()
    df["text"] = df["text"].map(light_clean)
    return df.reset_index(drop=True)


def load_pool(
    paths: Sequence[str | Path],
    tax: Taxonomy,
    *,
    exclude_texts: Sequence[str] = (),
    weight: float = 0.85,
    max_per_label: int | None = None,
    min_words: int = 25,
    max_words: int = 400,
    query: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load extra labelled passages (e.g. a community pool) for the training side only.

    Rows are never used for validation. Labels outside the taxonomy are dropped, and so are
    duplicates and anything whose text also appears in `exclude_texts` (train/test).
    """
    columns = ["id", "prompt_id", "text", "model", "source", "weight", "y", "y_provider"]
    if not paths:
        return pd.DataFrame(columns=columns)

    frames = []
    for path in paths:
        df = _read(path)
        if not {"text", "model"} <= set(df.columns):
            raise ValueError(f"{path}: a pool file needs `text` and `model` columns")
        if query:
            df = df.query(query)
        df = df.copy()
        df["source"] = df["source"].astype(str) if "source" in df.columns else Path(path).stem
        frames.append(df)
    pool = pd.concat(frames, ignore_index=True)

    pool = pool[pool["model"].isin(tax.models)].copy()
    pool["text"] = pool["text"].astype(str).map(light_clean)
    words = n_words(pool["text"])
    pool = pool[(words >= min_words) & (words <= max_words)]

    keys = pool["text"].map(text_key)
    banned = {text_key(t) for t in exclude_texts}
    pool = pool[~keys.isin(banned) & ~keys.duplicated()].copy()
    keys = pool["text"].map(text_key)

    if "prompt_id" in pool.columns:
        pool["prompt_id"] = "pool_" + pool["prompt_id"].astype(str)
    else:
        pool["prompt_id"] = "pool_" + keys.str[:12]
    pool["id"] = "pool_" + keys.str[:16]

    if max_per_label:
        pool = (
            pool.groupby("model", group_keys=False)[pool.columns.tolist()]
            .apply(lambda g: g.sample(min(len(g), max_per_label), random_state=seed))
            .reset_index(drop=True)
        )
    pool["weight"] = float(weight)
    return _attach_labels(pool, tax)[columns].reset_index(drop=True)


def class_balanced_weights(df: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Source weight x inverse class frequency, normalised to mean 1.

    The metric is balanced accuracy, so every class should carry the same total weight
    even when the pool covers the labels unevenly.
    """
    w = df["weight"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy()
    mass = np.bincount(y, weights=w, minlength=n_classes)
    w = w / np.maximum(mass[y], 1e-12)
    return (w / w.mean()).astype(np.float32)
