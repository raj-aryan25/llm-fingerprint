"""One small encoder, three interchangeable ways of turning it into a two-step decision.

    reader  the System One model. A single scalar scorer is applied wherever the codec says an
            option is read (one [CLS] per option in `pairwise` mode, one [MASK] per option in
            `joint` mode). The options are text, so the same weights serve any schema.
    fixed   the classic hierarchy baseline: Linear(d, K1) for decision 1 and
            Linear(d + emb(parent), L) masked to that parent's options for decision 2.
    flat    the plain classifier baseline: Linear(d, L) over leaves; decision 1 is obtained by
            summing leaf probabilities.

All three return `Steps`, so training, composition, calibration and evaluation are shared. If the
reader does not beat `flat` on your data, the typed-decision interface is buying nothing there.
"""

from __future__ import annotations

import torch
from torch import nn

from s1mini.codec import Layout
from s1mini.schema import Schema
from s1mini.steps import Steps

HEADS = ("reader", "fixed", "flat")


class S1Model(nn.Module):
    def __init__(self, encoder: nn.Module, schema: Schema, layout: Layout, head: str = "reader",
                 scorer_hidden: int = 256, parent_dim: int = 32, dropout: float = 0.1, max_rows: int = 128):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, got {head!r}")
        self.encoder, self.head = encoder, head
        self.n_parents, self.n_leaves, self.n_slots = schema.n_parents, schema.n_leaves, layout.n_slots
        self.max_rows = int(max_rows)
        d = int(encoder.config.hidden_size)
        self.drop = nn.Dropout(dropout)

        def buf(name: str, values, dtype=torch.long) -> None:
            self.register_buffer(name, torch.as_tensor(values, dtype=dtype), persistent=False)

        buf("leaf_parent", schema.leaf_parent)
        buf("mask", schema.mask, torch.bool)
        if head == "reader":
            self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, scorer_hidden), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(scorer_hidden, 1))
            leaf, none = layout.slots_of("leaf"), layout.slots_of("none")
            buf("parent_slots", layout.slots_of("parent"))
            buf("leaf_slots", leaf)
            buf("leaf_slot_parent", [int(schema.leaf_parent[layout.slots[s].index]) for s in leaf])
            buf("leaf_slot_leaf", [layout.slots[s].index for s in leaf])
            buf("free_parent", [int(schema.leaf_parent[i]) for i in layout.free_leaves])
            buf("free_leaf", list(layout.free_leaves))
            buf("none_slots", none)
            buf("none_parent", [layout.slots[s].index for s in none])
        elif head == "fixed":
            self.step1 = nn.Linear(d, self.n_parents)
            self.parent_emb = nn.Embedding(self.n_parents, parent_dim)
            self.step2 = nn.Linear(d + parent_dim, self.n_leaves)
        else:
            self.leaf = nn.Linear(d, self.n_leaves)

    # ---- encoder access ------------------------------------------------------
    def _hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def _pooled(self, batch: dict) -> torch.Tensor:
        h = self._hidden(batch["input_ids"], batch["attention_mask"])
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        return self.drop((h * m).sum(1) / m.sum(1).clamp(min=1))

    def _read(self, batch: dict) -> torch.Tensor:
        """Hidden state at every read position. Inference over many per-option rows runs in slices."""
        input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
        rows, pos = batch["read_row"], batch["read_pos"]
        if self.training or input_ids.shape[0] <= self.max_rows:
            return self._hidden(input_ids, attention_mask)[rows, pos]
        vec = None
        for start in range(0, input_ids.shape[0], self.max_rows):
            sel = (rows >= start) & (rows < start + self.max_rows)
            part = self._hidden(input_ids[start:start + self.max_rows],
                                attention_mask[start:start + self.max_rows])[rows[sel] - start, pos[sel]]
            if vec is None:
                vec = part.new_zeros((rows.shape[0], part.shape[1]))
            vec[sel] = part
        return vec

    # ---- heads ---------------------------------------------------------------
    def forward(self, batch: dict) -> Steps:
        if self.head == "reader":
            return self._reader(batch)
        pooled = self._pooled(batch)
        b = pooled.shape[0]
        if self.head == "flat":
            leaf = self.leaf(pooled)  # [B, L]
            step2 = leaf.unsqueeze(1).expand(b, self.n_parents, -1).masked_fill(~self.mask.unsqueeze(0), float("-inf"))
            # log-sum-exp over a parent's leaves is that parent's (unnormalised) log marginal, so
            # P1 * P2 reproduces the flat leaf softmax exactly
            return Steps(torch.logsumexp(step2, dim=-1), step2, self.leaf_parent)
        cond_in = torch.cat([pooled.unsqueeze(1).expand(b, self.n_parents, -1),
                             self.parent_emb.weight.unsqueeze(0).expand(b, -1, -1)], dim=-1)
        step2 = self.step2(cond_in).masked_fill(~self.mask.unsqueeze(0), float("-inf"))
        return Steps(self.step1(pooled), step2, self.leaf_parent)

    def _reader(self, batch: dict) -> Steps:
        scores = self.scorer(self._read(batch)).squeeze(-1)
        b = int(batch["n_examples"])
        flat = scores.new_zeros((b, self.n_slots))
        flat[batch["read_example"], batch["read_slot"]] = scores
        step2 = flat.new_full((b, self.n_parents, self.n_leaves), float("-inf"))
        step2[:, self.leaf_slot_parent, self.leaf_slot_leaf] = flat[:, self.leaf_slots]
        if self.free_leaf.numel():
            step2[:, self.free_parent, self.free_leaf] = 0.0
        none = None
        if self.none_slots.numel():
            none = flat.new_full((b, self.n_parents), float("-inf"))
            none[:, self.none_parent] = flat[:, self.none_slots]
        return Steps(flat[:, self.parent_slots], step2, self.leaf_parent, none, batch.get("asked"))
