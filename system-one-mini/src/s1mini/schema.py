"""The decision schema: two questions, where the options of the second depend on the answer to the first.

    decision 1   one question, K1 options ("parents")
    decision 2   one question per parent, asked *given* that parent, over that parent's own options

A leaf is one (parent, child) pair. The same child name may appear under several parents, so leaves
are identified by position, and displayed as "parent/child".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import yaml


@dataclass(frozen=True)
class Schema:
    name: str
    step1_name: str
    step1_question: str
    step2_name: str
    step2_question: str
    none_label: str
    parents: tuple[str, ...]
    children: tuple[tuple[str, ...], ...]  # children[a] = decision-2 options given parent a
    descriptions: tuple[tuple[str, str], ...] = ()  # option name -> text shown to the model

    # ---- construction -------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict) -> "Schema":
        tree = raw.get("tree") or {}
        if len(tree) < 2:
            raise ValueError("a schema needs at least two decision-1 options under `tree`")
        for parent, kids in tree.items():
            if not kids:
                raise ValueError(f"decision-1 option {parent!r} has no decision-2 options")
            if len(set(map(str, kids))) != len(kids):
                raise ValueError(f"decision-1 option {parent!r} lists a decision-2 option twice")
        step1, step2 = raw.get("step1") or {}, raw.get("step2") or {}
        return cls(
            name=str(raw.get("name", "task")),
            step1_name=str(step1.get("name", "decision_1")),
            step1_question=str(step1.get("question", "Which option applies?")),
            step2_name=str(step2.get("name", "decision_2")),
            step2_question=str(step2.get("question", "Which option applies?")),
            none_label=str(step2.get("none", "none of these")),
            parents=tuple(str(p) for p in tree),
            children=tuple(tuple(str(c) for c in kids) for kids in tree.values()),
            descriptions=tuple(sorted((str(k), str(v)) for k, v in (raw.get("descriptions") or {}).items())),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Schema":
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "step1": {"name": self.step1_name, "question": self.step1_question},
            "step2": {"name": self.step2_name, "question": self.step2_question, "none": self.none_label},
            "tree": {p: list(kids) for p, kids in zip(self.parents, self.children)},
            "descriptions": dict(self.descriptions),
        }

    # ---- sizes and index maps ------------------------------------------
    @property
    def n_parents(self) -> int:
        return len(self.parents)

    @property
    def n_leaves(self) -> int:
        return sum(len(kids) for kids in self.children)

    @property
    def leaf_parent(self) -> np.ndarray:
        """[L] parent index of every leaf."""
        return np.asarray([a for a, kids in enumerate(self.children) for _ in kids], dtype=np.int64)

    @property
    def leaf_child(self) -> tuple[str, ...]:
        """[L] the decision-2 option name of every leaf."""
        return tuple(c for kids in self.children for c in kids)

    @property
    def leaf_names(self) -> tuple[str, ...]:
        """[L] unambiguous display names, "parent/child"."""
        return tuple(f"{p}/{c}" for p, kids in zip(self.parents, self.children) for c in kids)

    @property
    def mask(self) -> np.ndarray:
        """[P, L] True where leaf l belongs to parent a."""
        mask = np.zeros((self.n_parents, self.n_leaves), dtype=bool)
        mask[self.leaf_parent, np.arange(self.n_leaves)] = True
        return mask

    def leaves_of(self, parent: int) -> np.ndarray:
        return np.flatnonzero(self.leaf_parent == parent)

    def label(self, option: str) -> str:
        """What the model reads for an option: "name: description" when a description exists."""
        text = dict(self.descriptions).get(option)
        return f"{option}: {text}" if text else option

    # ---- encoding labels -------------------------------------------------
    def encode(self, step2: Iterable[str], step1: Iterable[str] | None = None) -> np.ndarray:
        """Leaf index for every row. Without `step1`, decision-2 names must be unique across parents."""
        if step1 is None:
            lookup: dict[str, int] = {}
            ambiguous = set()
            for leaf, child in enumerate(self.leaf_child):
                if child in lookup:
                    ambiguous.add(child)
                lookup[child] = leaf
            out = []
            for child in map(str, step2):
                if child in ambiguous:
                    raise ValueError(f"{child!r} appears under several {self.step1_name} options; "
                                     f"the data needs a {self.step1_name} column as well")
                if child not in lookup:
                    raise ValueError(f"label {child!r} is not in the schema")
                out.append(lookup[child])
            return np.asarray(out, dtype=np.int64)
        pairs = {(p, c): i for i, (p, c) in enumerate(zip(np.asarray(self.parents)[self.leaf_parent], self.leaf_child))}
        try:
            return np.asarray([pairs[(str(p), str(c))] for p, c in zip(step1, step2)], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"({self.step1_name}, {self.step2_name}) = {exc.args[0]!r} is not in the schema") from None

    def decode(self, leaves: Sequence[int]) -> list[tuple[str, str]]:
        lp, lc = self.leaf_parent, self.leaf_child
        return [(self.parents[int(lp[i])], lc[int(i)]) for i in leaves]
