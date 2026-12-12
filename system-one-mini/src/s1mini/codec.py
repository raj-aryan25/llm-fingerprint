"""How a state and the decision schema become token sequences, and where the model reads.

Three input layouts, one per way of scoring options:

    plain     [CLS] state [SEP]
              for the fixed and flat heads, which never see the option text.

    pairwise  [CLS] question [SEP] option [SEP] state [SEP]          one sequence per option
              the per-option reader: each option is scored on its own from the [CLS] state, so the
              result cannot depend on option order. Decision 2's question carries decision 1's
              outcome as text ("... | given: provider = openai").

    joint     [CLS] state [SEP] question option [MASK] option [MASK] ... [SEP]     one sequence
              every option of every question is scored from its own [MASK] in a single pass.
              Cheaper, but options see each other, so order can matter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from s1mini.schema import Schema


@dataclass(frozen=True)
class Slot:
    """One option of one question."""

    kind: str  # "parent" | "leaf" | "none"
    index: int  # parent index for parent and none slots, leaf index for leaf slots
    question: int
    text: str


@dataclass(frozen=True)
class Question:
    parent: int | None  # None for decision 1; the assumed decision-1 outcome for decision 2
    text: str
    slots: tuple[int, ...]


class Layout:
    """Every question and option in canonical order. No tokenizer, no tensors."""

    def __init__(self, schema: Schema, none_option: bool = True, skip_single_child: bool = True):
        self.schema = schema
        self.slots: list[Slot] = []
        self.questions: list[Question] = []
        self.free_leaves: list[int] = []  # only child of a parent whose decision 2 is not asked
        self.none_offered = np.zeros(schema.n_parents, dtype=bool)

        def add(parent: int | None, text: str, options: list[tuple[str, int, str]]) -> None:
            q, first = len(self.questions), len(self.slots)
            self.slots.extend(Slot(kind, index, q, label) for kind, index, label in options)
            self.questions.append(Question(parent, text, tuple(range(first, len(self.slots)))))

        add(None, f"[step 1] {schema.step1_question}",
            [("parent", a, schema.label(name)) for a, name in enumerate(schema.parents)])
        leaf_child = schema.leaf_child
        for a, name in enumerate(schema.parents):
            leaves = [int(i) for i in schema.leaves_of(a)]
            offer_none = none_option and (len(leaves) > 1 or not skip_single_child)
            if len(leaves) == 1 and not offer_none:
                self.free_leaves.append(leaves[0])  # the answer is certain given the parent
                continue
            options = [("leaf", i, schema.label(leaf_child[i])) for i in leaves]
            if offer_none:
                options.append(("none", a, schema.none_label))
                self.none_offered[a] = True
            add(a, f"[step 2] {schema.step2_question} | given: {schema.step1_name} = {name}", options)

        self.n_slots = len(self.slots)
        self.question_of_parent = {q.parent: i for i, q in enumerate(self.questions) if q.parent is not None}

    def slots_of(self, kind: str) -> list[int]:
        return [i for i, s in enumerate(self.slots) if s.kind == kind]


def pad_ids(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids, mask


class Codec:
    def __init__(self, tok, layout: Layout, mode: str, max_state_tokens: int = 384):
        if mode not in ("plain", "pairwise", "joint"):
            raise ValueError(f"unknown input layout {mode!r}")
        if tok.cls_token_id is None or tok.sep_token_id is None:
            raise ValueError("this codebase expects an encoder tokenizer with [CLS] and [SEP] tokens")
        if mode == "joint" and tok.mask_token_id is None:
            raise ValueError("the joint reader needs a tokenizer with a [MASK] token")
        if tok.pad_token_id is None:
            raise ValueError("the tokenizer has no padding token")
        self.tok, self.layout, self.mode = tok, layout, mode
        self.max_state_tokens = int(max_state_tokens)

        def ids(text: str) -> list[int]:
            return list(tok(text, add_special_tokens=False)["input_ids"])

        self.cls, self.sep, self.mask = [tok.cls_token_id], [tok.sep_token_id], [tok.mask_token_id]
        self.q_ids = [ids(q.text) for q in layout.questions]
        self.opt_ids = [ids(s.text) for s in layout.slots]

    def encode(self, states) -> list[list[int]]:
        """Token ids of each state alone, truncated to the state budget."""
        return self.tok([str(s) for s in states], add_special_tokens=False, truncation=True,
                        max_length=self.max_state_tokens)["input_ids"]

    # ---- layouts -------------------------------------------------------------
    def _pair(self, state: list[int], slot: int) -> list[int]:
        q = self.layout.slots[slot].question
        return self.cls + self.q_ids[q] + self.sep + self.opt_ids[slot] + self.sep + list(state) + self.sep

    def _joint(self, state: list[int], rng: np.random.Generator | None) -> tuple[list[int], list[int]]:
        layout = self.layout
        seq = self.cls + list(state) + self.sep
        where = [0] * layout.n_slots
        later = list(range(1, len(layout.questions)))
        if rng is not None:
            rng.shuffle(later)
        for q in [0] + later:
            seq = seq + self.q_ids[q]
            slots = list(layout.questions[q].slots)
            if rng is not None:  # "none of these" stays last
                real = [s for s in slots if layout.slots[s].kind != "none"]
                rng.shuffle(real)
                slots = real + [s for s in slots if layout.slots[s].kind == "none"]
            for s in slots:
                seq = seq + self.opt_ids[s] + self.mask
                where[s] = len(seq) - 1
        return seq + self.sep, where

    # ---- batches -------------------------------------------------------------
    def collate(self, ids: list[list[int]], idx, questions: list[list[int]] | None = None,
                rng: np.random.Generator | None = None) -> dict:
        """Build one batch.

        questions  pairwise only: which questions to read for each example (default: all of them).
        rng        joint only: shuffle the order of options and of decision-2 groups.
        """
        layout = self.layout
        n = len(idx)
        if self.mode == "plain":
            input_ids, attention_mask = pad_ids([self.cls + list(ids[i]) + self.sep for i in idx], self.tok.pad_token_id)
            return {"input_ids": input_ids, "attention_mask": attention_mask, "n_examples": n}

        seqs: list[list[int]] = []
        row: list[int] = []
        pos: list[int] = []
        example: list[int] = []
        slot: list[int] = []
        asked = torch.ones((n, layout.schema.n_parents), dtype=torch.bool)
        if self.mode == "joint":
            for b, i in enumerate(idx):
                seq, where = self._joint(ids[i], rng)
                seqs.append(seq)
                row += [b] * layout.n_slots
                pos += where
                example += [b] * layout.n_slots
                slot += range(layout.n_slots)
        else:
            if questions is not None:
                asked[:] = False
            for b, i in enumerate(idx):
                for q in (range(len(layout.questions)) if questions is None else questions[b]):
                    if layout.questions[q].parent is not None:
                        asked[b, layout.questions[q].parent] = True
                    for s in layout.questions[q].slots:
                        row.append(len(seqs))
                        seqs.append(self._pair(ids[i], s))
                        pos.append(0)
                        example.append(b)
                        slot.append(s)
        input_ids, attention_mask = pad_ids(seqs, self.tok.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "n_examples": n, "asked": asked,
                "read_row": torch.tensor(row, dtype=torch.long), "read_pos": torch.tensor(pos, dtype=torch.long),
                "read_example": torch.tensor(example, dtype=torch.long), "read_slot": torch.tensor(slot, dtype=torch.long)}
