"""Per-passage feature cache.

Dense features are keyed by the passage text, so each passage is featurised once no matter how
many folds, members or runs ask for it. The LM pass in particular is expensive.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ntl.features import stylometry


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class FeatureCache:
    def __init__(self, path: Path, compute: Callable[[list[str]], np.ndarray], dtype=np.float32):
        self.path = Path(path)
        self.compute = compute
        self.dtype = dtype
        self.index: dict[str, int] = {}
        self.data: np.ndarray | None = None
        keys_path = self.path.with_suffix(".keys.txt")
        if self.path.exists() and keys_path.exists():
            self.data = np.load(self.path)
            self.index = {k: i for i, k in enumerate(keys_path.read_text().split())}

    def get(self, texts: Sequence[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        keys = [_key(t) for t in texts]
        missing: dict[str, str] = {}
        for k, t in zip(keys, texts):
            if k not in self.index and k not in missing:
                missing[k] = t
        if missing:
            new = np.asarray(self.compute(list(missing.values())), dtype=self.dtype)
            base = 0 if self.data is None else len(self.data)
            self.data = new if self.data is None else np.concatenate([self.data, new], axis=0)
            for offset, k in enumerate(missing):
                self.index[k] = base + offset
            self._save()
        return self.data[[self.index[k] for k in keys]].astype(np.float32)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.path, self.data)
        ordered = sorted(self.index, key=self.index.get)
        self.path.with_suffix(".keys.txt").write_text("\n".join(ordered))


class FeatureStore:
    """Named dense features: `stylometry`, `surprisal`, `lm_emb`."""

    NAMES = ("stylometry", "surprisal", "lm_emb")

    def __init__(self, cfg, cache_dir: Path):
        self.cfg = cfg
        self.cache_dir = Path(cache_dir)
        self._caches: dict[str, FeatureCache] = {}
        self._lm = None

    def _style_cache(self) -> FeatureCache:
        if "stylometry" not in self._caches:
            n_jobs = int(self.cfg.get_path("features.stylometry.n_jobs", 1))
            self._caches["stylometry"] = FeatureCache(
                self.cache_dir / "stylometry.npy", lambda t: stylometry.extract(t, n_jobs=n_jobs)
            )
        return self._caches["stylometry"]

    def _lm_cache(self) -> FeatureCache:
        if "lm" not in self._caches:
            from ntl.features.lm import LMFeaturizer

            lm_cfg = dict(self.cfg.get_path("features.lm", {}))
            self._lm = LMFeaturizer(**lm_cfg)
            tag = hashlib.sha1(repr(sorted(lm_cfg.items())).encode()).hexdigest()[:10]
            self._caches["lm"] = FeatureCache(self.cache_dir / f"lm_{tag}.npy", self._lm.compute, np.float16)
        return self._caches["lm"]

    def get(self, name: str, texts: Sequence[str]) -> np.ndarray:
        if name == "stylometry":
            return self._style_cache().get(texts)
        if name in ("surprisal", "lm_emb"):
            arr = self._lm_cache().get(texts)
            n = self._lm.n_surprisal
            return arr[:, :n] if name == "surprisal" else arr[:, n:]
        raise KeyError(f"unknown feature {name!r}; choose from {self.NAMES}")

    def concat(self, names: Sequence[str], texts: Sequence[str]) -> np.ndarray:
        return np.concatenate([self.get(n, texts) for n in names], axis=1)

    def release(self) -> None:
        """Free the reference LM (call before loading a large model for fine-tuning)."""
        if self._lm is not None:
            self._lm.release()
