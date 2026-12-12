"""Sparse n-gram views of a passage, including topic-masked ("distorted") views.

Plain character and word n-grams carry style but also topic, and topic is a trap here because
test prompts are unseen. Text distortion (Stamatatos, 2017) keeps only the most frequent words
and replaces everything else with placeholders, so the n-grams describe sentence skeletons,
punctuation habits and function-word use rather than subject matter.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from ntl.features.stylometry import FUNCTION_WORDS

_TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?:[.,]\d+)*|\s+|.", re.S)
WORD_PUNCT_PATTERN = r"(?u)\b\w+\b|[^\w\s]"


def distort(text: str, keep: frozenset[str] | set[str], mode: str = "dvma") -> str:
    """Mask every word outside `keep`.

    dvma   each letter becomes `*` (word length survives); a leading capital becomes `A`
    dvsa   the whole word becomes a single `*` (or `A*` when capitalised)
    suffix like dvsa, but the last three letters survive (keeps -ing, -ly, -tion habits)
    Digits become `#`. Punctuation and whitespace are untouched.
    """
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        head = tok[0]
        if head.isalpha():
            if tok.lower() in keep:
                out.append(tok)
            elif mode == "dvma":
                out.append(("A" if head.isupper() else "*") + "*" * (len(tok) - 1))
            elif mode == "suffix":
                out.append(("A" if head.isupper() else "") + "*" + (tok[-3:].lower() if len(tok) > 5 else ""))
            else:
                out.append("A*" if head.isupper() else "*")
        elif head.isdigit():
            out.append("#" * len(tok) if mode == "dvma" else "#")
        else:
            out.append(tok)
    return "".join(out)


def edge_text(text: str, n: int) -> str:
    """The first and last `n` words with boundary markers: how a passage opens and closes."""
    words = text.split()
    if len(words) <= 2 * n:
        return "^ " + " ".join(words) + " $"
    return "^ " + " ".join(words[:n]) + " ~ " + " ".join(words[-n:]) + " $"


class NgramView:
    """One TF-IDF view, optionally over distorted text or over the passage edges."""

    def __init__(self, spec: dict):
        spec = dict(spec)
        self.name = spec.pop("name")
        self.weight = float(spec.pop("weight", 1.0))
        self.distort_cfg = spec.pop("distort", None)
        self.edges = spec.pop("edges", None)
        self.keep: frozenset[str] = frozenset()
        if "ngram_range" in spec:
            spec["ngram_range"] = tuple(spec["ngram_range"])
        if spec.get("analyzer", "word") == "word":
            spec.setdefault("token_pattern", WORD_PUNCT_PATTERN)
        spec.setdefault("sublinear_tf", True)
        spec.setdefault("min_df", 2)
        # lowercase=False: capitalisation is signal
        self.vectorizer = TfidfVectorizer(lowercase=False, dtype=np.float32, **spec)

    def _prepare(self, texts: Sequence[str], fit: bool) -> list[str]:
        if self.edges:
            texts = [edge_text(t, int(self.edges)) for t in texts]
        if self.distort_cfg:
            if fit:
                top_k = int(self.distort_cfg.get("top_k", 300))
                counts: Counter[str] = Counter()
                for t in texts:
                    counts.update(w.lower() for w in re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", t))
                self.keep = frozenset(FUNCTION_WORDS) | frozenset(w for w, _ in counts.most_common(top_k))
            mode = self.distort_cfg.get("mode", "dvma")
            texts = [distort(t, self.keep, mode) for t in texts]
        return list(texts)

    def fit_transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        return self.vectorizer.fit_transform(self._prepare(texts, fit=True)) * self.weight

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        return self.vectorizer.transform(self._prepare(texts, fit=False)) * self.weight


class NgramViews:
    """Several views stacked side by side into one sparse matrix."""

    def __init__(self, specs: Sequence[dict]):
        if not specs:
            raise ValueError("at least one n-gram view is required")
        self.views = [NgramView(dict(s)) for s in specs]

    def fit_transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        return sparse.hstack([v.fit_transform(texts) for v in self.views]).tocsr()

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        return sparse.hstack([v.transform(texts) for v in self.views]).tocsr()
