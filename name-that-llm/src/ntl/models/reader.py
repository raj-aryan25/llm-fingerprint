"""Option-reader pathway: the Jev-style way to produce the two-step decision.

The fixed-head pathway (`ntl.models.neural.HierTextClassifier`) pools the passage into one vector
and applies a linear layer per decision; the label names never enter the model. Here the decisions
are *written out*: each question and each of its options is text, and the model returns one score
per option by reading the hidden state at that option. Nothing is generated.

Two ways of reading, matching the two open-source families:

    joint     one forward pass per passage. The passage is followed by decision 1 with its
              options, then decision 2 once per possible outcome of decision 1. Every option ends
              in a marker and is scored from the hidden state there (`[MASK]` markers for
              encoders, option-end states for decoders). The passage is encoded once. Costs
              roughly 2x a fixed-head pass; a causal decoder sees only the options written before
              the one it is scoring, so the result depends on option order (`shuffle_options`).
    pairwise  one forward pass per (question, option) pair, cross-encoder style. Independent of
              option order by construction, but about 30 passes per passage here.

Either way the scores land in the same `HierOutput` as the fixed head produces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ntl.models.hf import pick_device, prepare_backbone
from ntl.models.hier import HierOutput, none_offered
from ntl.taxonomy import Taxonomy

DEFAULT_QUESTIONS = {
    "step1": "Decision 1: which provider's model wrote the passage?",
    "step2": "Decision 2, given that decision 1 is {provider}: which model wrote the passage?",
}
DEFAULT_NONE_LABEL = "none of these"


@dataclass(frozen=True)
class Slot:
    """One option of one question."""

    kind: str  # "provider" | "leaf" | "none"
    index: int  # provider index for provider and none slots, model index for leaf slots
    question: int
    label: str


@dataclass(frozen=True)
class Question:
    provider: int | None  # None for decision 1; the assumed decision-1 outcome for decision 2
    text: str
    slots: tuple[int, ...]


class ReaderSpec:
    """Every question and option in a fixed canonical order. No tokenizer, no tensors."""

    def __init__(self, tax: Taxonomy, mcfg: dict):
        rcfg = mcfg.get("reader") or {}
        texts = {**DEFAULT_QUESTIONS, **(rcfg.get("questions") or {})}
        describe = rcfg.get("descriptions") or {}
        none_label = rcfg.get("none_label", DEFAULT_NONE_LABEL)
        offered = none_offered(tax, bool(mcfg.get("none_option", True)),
                               bool(mcfg.get("skip_single_child", True))).numpy()

        self.tax = tax
        self.slots: list[Slot] = []
        self.questions: list[Question] = []

        def add_question(provider: int | None, text: str, options: list[tuple[str, int, str]]) -> None:
            q = len(self.questions)
            first = len(self.slots)
            self.slots.extend(Slot(kind, index, q, label) for kind, index, label in options)
            self.questions.append(Question(provider, text, tuple(range(first, len(self.slots)))))

        add_question(None, texts["step1"],
                     [("provider", p, str(describe.get(name, name))) for p, name in enumerate(tax.providers)])
        self.free_leaves: list[int] = []  # only child of a provider whose decision 2 is not asked
        for p, name in enumerate(tax.providers):
            children = [int(m) for m in tax.children(p)]
            if len(children) == 1 and not offered[p]:
                self.free_leaves.append(children[0])
                continue
            options = [("leaf", m, str(describe.get(tax.models[m], tax.models[m]))) for m in children]
            if offered[p]:
                options.append(("none", p, str(none_label)))
            add_question(p, texts["step2"].format(provider=describe.get(name, name)), options)

        self.n_slots = len(self.slots)
        self.question_of_provider = {q.provider: i for i, q in enumerate(self.questions) if q.provider is not None}

    def slots_of(self, kind: str) -> list[int]:
        return [i for i, s in enumerate(self.slots) if s.kind == kind]


def pad_ids(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token id lists into `input_ids` and `attention_mask`."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids, mask


class ReaderCodec:
    """Turns passages into the token sequences an `OptionReader` reads, and says where to read."""

    def __init__(self, tok, spec: ReaderSpec, mcfg: dict):
        rcfg = mcfg.get("reader") or {}
        self.tok, self.spec = tok, spec
        self.max_length = int(mcfg.get("max_length", 384))  # budget for the passage alone
        self.mode = rcfg.get("mode", "joint")
        if self.mode not in ("joint", "pairwise"):
            raise ValueError(f"reader.mode must be 'joint' or 'pairwise', got {self.mode!r}")
        self.shuffle = bool(rcfg.get("shuffle_options", True))
        self.wrong_rate = float(rcfg.get("wrong_parent_rate", 0.25))
        causal = rcfg.get("causal")
        self.encoder = (tok.mask_token_id is not None and tok.cls_token_id is not None) if causal is None \
            else not causal

        def ids(text: str) -> list[int]:
            return list(tok(text, add_special_tokens=False)["input_ids"])

        if self.encoder:
            sep = [tok.sep_token_id] if tok.sep_token_id is not None else ids(" | ")
            self.lead, self.gap, self.tail = [tok.cls_token_id], sep, sep
            self.marker, newline = [tok.mask_token_id], []
        else:
            newline = ids("\n") or ids(" ;") or [tok.eos_token_id]
            bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
            self.lead, self.gap, self.tail = bos + ids("Passage:\n"), ids("\n\n") or newline, []
            self.marker = newline
        self.sep = self.gap
        self.q_ids = [ids(q.text) + newline for q in spec.questions]
        self.opt_ids = [ids(("" if self.encoder and self.mode == "pairwise" else "- ") + s.label)
                        for s in spec.slots]
        fixed = sum(map(len, self.q_ids)) + sum(len(o) + len(self.marker) for o in self.opt_ids)
        self.overhead = len(self.lead) + len(self.gap) + len(self.tail) + (fixed if self.mode == "joint" else 0)

    def encode(self, texts) -> list[list[int]]:
        return self.tok(list(texts), add_special_tokens=False, truncation=True,
                        max_length=self.max_length)["input_ids"]

    # ---- layouts -------------------------------------------------------------
    def _joint(self, passage: list[int], rng: np.random.Generator | None) -> tuple[list[int], list[int]]:
        """passage, decision 1 and its options, then every decision-2 group. Returns ids and one position per slot."""
        spec = self.spec
        seq = self.lead + list(passage) + self.gap
        where = [0] * spec.n_slots
        later = list(range(1, len(spec.questions)))
        if rng is not None:
            rng.shuffle(later)
        for q in [0] + later:
            seq = seq + self.q_ids[q]
            slots = list(spec.questions[q].slots)
            if rng is not None:  # "none of these" stays last, as a reader would expect
                real = [s for s in slots if spec.slots[s].kind != "none"]
                rng.shuffle(real)
                slots = real + [s for s in slots if spec.slots[s].kind == "none"]
            for s in slots:
                seq = seq + self.opt_ids[s] + self.marker
                where[s] = len(seq) - 1
        return seq + self.tail, where

    def _pair(self, passage: list[int], slot: int) -> tuple[list[int], int]:
        """One (question, option) pair with the passage."""
        q = self.spec.slots[slot].question
        if self.encoder:  # [CLS] question [SEP] option [SEP] passage [SEP], read at [CLS]
            return self.lead + self.q_ids[q] + self.sep + self.opt_ids[slot] + self.sep + list(passage) + self.tail, 0
        seq = self.lead + list(passage) + self.gap + self.q_ids[q] + self.opt_ids[slot] + self.marker
        return seq, len(seq) - 1  # a causal model has seen everything only at the last token

    def _train_questions(self, y: int, rng: np.random.Generator) -> list[int]:
        """Pairwise training reads decision 1, decision 2 under the true provider, and sometimes a wrong one."""
        spec = self.spec
        gold = int(spec.tax.leaf_provider[y])
        qs = [0]
        if gold in spec.question_of_provider:
            qs.append(spec.question_of_provider[gold])
        wrong = [q for p, q in spec.question_of_provider.items()
                 if p != gold and spec.slots[spec.questions[q].slots[-1]].kind == "none"]
        if wrong and rng.random() < self.wrong_rate:
            qs.append(int(rng.choice(wrong)))
        return qs

    # ---- batches -------------------------------------------------------------
    def collate(self, ids: list[list[int]], idx: np.ndarray, y: np.ndarray | None = None,
                rng: np.random.Generator | None = None) -> dict:
        """`y` and `rng` are passed only while training."""
        spec = self.spec
        seqs: list[list[int]] = []
        row: list[int] = []
        pos: list[int] = []
        example: list[int] = []
        slot: list[int] = []
        asked = None
        if self.mode == "joint":
            for b, i in enumerate(idx):
                seq, where = self._joint(ids[i], rng if self.shuffle else None)
                seqs.append(seq)
                row += [b] * spec.n_slots
                pos += where
                example += [b] * spec.n_slots
                slot += range(spec.n_slots)
        else:
            training = y is not None and rng is not None
            if training:
                asked = torch.zeros((len(idx), spec.tax.n_providers), dtype=torch.bool)
            for b, i in enumerate(idx):
                questions = self._train_questions(int(y[b]), rng) if training else range(len(spec.questions))
                for q in questions:
                    if asked is not None and spec.questions[q].provider is not None:
                        asked[b, spec.questions[q].provider] = True
                    for s in spec.questions[q].slots:
                        seq, where = self._pair(ids[i], s)
                        row.append(len(seqs))
                        seqs.append(seq)
                        pos.append(where)
                        example.append(b)
                        slot.append(s)
        input_ids, attention_mask = pad_ids(seqs, self.tok.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "read_row": torch.tensor(row), "read_pos": torch.tensor(pos),
                "read_example": torch.tensor(example), "read_slot": torch.tensor(slot),
                "n_examples": len(idx), "asked": asked}


class OptionReader(nn.Module):
    """Backbone + one scalar scorer applied at every option's read position."""

    def __init__(self, mcfg: dict, tax: Taxonomy, spec: ReaderSpec, device: str | None = None):
        super().__init__()
        rcfg = mcfg.get("reader") or {}
        self.device_name = pick_device(device or mcfg.get("device"))
        self.backbone, self.layers = prepare_backbone(mcfg, self.device_name)
        dim = int(self.backbone.config.hidden_size) * len(self.layers)
        hidden, dropout = int(rcfg.get("scorer_hidden", 256)), float(mcfg.get("dropout", 0.1))
        self.norm = nn.LayerNorm(dim)
        self.scorer = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.n_providers, self.n_models, self.n_slots = tax.n_providers, tax.n_models, spec.n_slots
        self.max_rows = int(rcfg.get("max_rows", 96))

        def buf(name: str, values) -> None:
            index = torch.tensor([int(v) for v in values], dtype=torch.long, device=self.device_name)
            self.register_buffer(name, index, persistent=False)

        leaf, none = spec.slots_of("leaf"), spec.slots_of("none")
        buf("leaf_provider", tax.leaf_provider)
        buf("provider_slots", spec.slots_of("provider"))
        buf("leaf_slots", leaf)
        buf("leaf_slot_parent", [tax.leaf_provider[spec.slots[s].index] for s in leaf])
        buf("leaf_slot_leaf", [spec.slots[s].index for s in leaf])
        buf("free_parent", [tax.leaf_provider[m] for m in spec.free_leaves])
        buf("free_leaf", spec.free_leaves)
        buf("none_slots", none)
        buf("none_provider", [spec.slots[s].index for s in none])
        for module in (self.norm, self.scorer):
            module.to(self.device_name)

    def _read(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, rows: torch.Tensor,
              pos: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return torch.cat([out.hidden_states[layer][rows, pos] for layer in self.layers], dim=-1).float()

    def forward(self, batch: dict, style: torch.Tensor | None = None) -> HierOutput:
        input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
        rows, pos = batch["read_row"], batch["read_pos"]
        if self.training or input_ids.shape[0] <= self.max_rows:
            vec = self._read(input_ids, attention_mask, rows, pos)
        else:  # inference over many per-option rows: run the backbone in slices
            vec = None
            for start in range(0, input_ids.shape[0], self.max_rows):
                sel = (rows >= start) & (rows < start + self.max_rows)
                part = self._read(input_ids[start:start + self.max_rows], attention_mask[start:start + self.max_rows],
                                  rows[sel] - start, pos[sel])
                if vec is None:
                    vec = part.new_zeros((rows.shape[0], part.shape[1]))
                vec[sel] = part
        scores = self.scorer(self.norm(vec)).squeeze(-1)

        b = int(batch["n_examples"])
        flat = scores.new_zeros((b, self.n_slots))
        flat[batch["read_example"], batch["read_slot"]] = scores
        cond = flat.new_full((b, self.n_providers, self.n_models), float("-inf"))
        cond[:, self.leaf_slot_parent, self.leaf_slot_leaf] = flat[:, self.leaf_slots]
        if self.free_leaf.numel():  # a provider with one model: that model is certain given the provider
            cond[:, self.free_parent, self.free_leaf] = 0.0
        none = None
        if self.none_slots.numel():
            none = flat.new_full((b, self.n_providers), float("-inf"))
            none[:, self.none_provider] = flat[:, self.none_slots]
        return HierOutput(flat[:, self.provider_slots], cond, self.leaf_provider, none, batch.get("asked"))
