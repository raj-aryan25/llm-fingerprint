"""The inference API: load a run directory, hand it a state, get a typed two-step decision back.

    from s1mini import SystemOne

    s1 = SystemOne.load("runs/name-that-llm-reader")
    d = s1.decide("The passage to attribute ...")
    d.step1.value, d.step1.prob      # decision 1 and its probability
    d.step2.value, d.step2.probs     # decision 2 given that answer, with the whole distribution
    d.path, d.confidence             # the final (parent, child) answer and P1 * P2 for it

No text is generated anywhere: every answer is a choice among the options the schema declares.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from s1mini.decide import Decision, Temperatures, compose, decisions
from s1mini.runtime import load_run, read


class SystemOne:
    def __init__(self, model, codec, schema, temps: Temperatures, cfg: dict):
        self.model, self.codec, self.schema, self.temps, self.cfg = model, codec, schema, temps, cfg
        dcfg = cfg.get("decide") or {}
        self.chain = dcfg.get("chain", "exact")
        self.beam = int(dcfg.get("beam", 3))
        self.abstain_leaf = dcfg.get("abstain_leaf")
        self.abstain_parent = dcfg.get("abstain_parent")

    @classmethod
    def load(cls, run_dir: str | Path, device: str | None = None) -> "SystemOne":
        return cls(*load_run(run_dir, device))

    def scores(self, states: Sequence[str], chain: str | None = None, beam: int | None = None,
               batch_size: int = 32) -> dict[str, np.ndarray]:
        """Raw option scores before any softmax, for callers that want to compose them differently."""
        return read(self.model, self.codec, self.codec.encode(states), chain or self.chain,
                    self.beam if beam is None else beam, batch_size)

    def decide_batch(self, states: Sequence[str], chain: str | None = None, beam: int | None = None,
                     calibrated: bool = True, batch_size: int = 32) -> list[Decision]:
        chain = chain or self.chain
        beam = self.beam if beam is None else beam
        logits = self.scores(states, chain, beam, batch_size)
        comp = compose(logits, self.schema, self.temps if calibrated else Temperatures(), chain, beam)
        return decisions(comp, self.schema, self.codec.layout.none_offered, chain, self.abstain_leaf, self.abstain_parent)

    def decide(self, state: str, chain: str | None = None, beam: int | None = None, calibrated: bool = True) -> Decision:
        """One state in, one typed decision out. `chain` is "exact", "greedy" or "beam"."""
        return self.decide_batch([state], chain, beam, calibrated)[0]
