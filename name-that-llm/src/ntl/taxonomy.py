"""Two-level label hierarchy (provider -> model).

Every hierarchical component in the codebase reads the label structure from here, so the
same code works for any dataset whose labels can be grouped into families.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import yaml


@dataclass(frozen=True)
class Taxonomy:
    providers: tuple[str, ...]
    models: tuple[str, ...]  # leaf labels, grouped by provider, fixed order
    model_to_provider: tuple[int, ...]  # leaf index -> provider index

    # ---- construction -------------------------------------------------
    @classmethod
    def from_dict(cls, mapping: dict[str, Sequence[str]]) -> "Taxonomy":
        providers, models, m2p = [], [], []
        for p_idx, (provider, leaves) in enumerate(mapping.items()):
            if not leaves:
                raise ValueError(f"provider {provider!r} has no models")
            providers.append(str(provider))
            for leaf in leaves:
                models.append(str(leaf))
                m2p.append(p_idx)
        if len(set(models)) != len(models):
            raise ValueError("duplicate model names in taxonomy")
        return cls(tuple(providers), tuple(models), tuple(m2p))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Taxonomy":
        with open(path) as fh:
            raw = yaml.safe_load(fh)
        return cls.from_dict(raw["providers"])

    @classmethod
    def infer(cls, labels: Iterable[str]) -> "Taxonomy":
        """Group labels by their leading alphabetic prefix (gpt-5.5 -> gpt, glm-5.3 -> glm).

        Fallback for datasets that ship without a taxonomy file.
        """
        groups: dict[str, list[str]] = {}
        for label in sorted(set(map(str, labels))):
            m = re.match(r"[A-Za-z]+", label)
            groups.setdefault(m.group(0).lower() if m else label, []).append(label)
        return cls.from_dict(groups)

    # ---- sizes ---------------------------------------------------------
    @property
    def n_providers(self) -> int:
        return len(self.providers)

    @property
    def n_models(self) -> int:
        return len(self.models)

    # ---- index helpers ---------------------------------------------------
    @property
    def leaf_provider(self) -> np.ndarray:
        """[M] provider index of every leaf."""
        return np.asarray(self.model_to_provider, dtype=np.int64)

    @property
    def mask(self) -> np.ndarray:
        """[P, M] boolean: mask[p, m] is True when model m belongs to provider p."""
        mask = np.zeros((self.n_providers, self.n_models), dtype=bool)
        mask[self.leaf_provider, np.arange(self.n_models)] = True
        return mask

    def children(self, provider: int) -> np.ndarray:
        return np.flatnonzero(self.leaf_provider == provider)

    def encode(self, labels: Iterable[str]) -> np.ndarray:
        lookup = {name: i for i, name in enumerate(self.models)}
        try:
            return np.asarray([lookup[str(l)] for l in labels], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"label {exc.args[0]!r} is not in the taxonomy") from None

    def decode(self, idx: Iterable[int]) -> list[str]:
        return [self.models[int(i)] for i in idx]

    def provider_probs(self, leaf_probs: np.ndarray) -> np.ndarray:
        """Marginalise [N, M] leaf probabilities to [N, P] provider probabilities."""
        out = np.zeros((leaf_probs.shape[0], self.n_providers), dtype=leaf_probs.dtype)
        np.add.at(out, (slice(None), self.leaf_provider), leaf_probs)
        return out

    def to_dict(self) -> dict[str, list[str]]:
        return {
            p: [m for m, pi in zip(self.models, self.model_to_provider) if pi == i]
            for i, p in enumerate(self.providers)
        }
