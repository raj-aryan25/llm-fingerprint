"""From raw option scores to a typed two-step decision.

Three ways of chaining the two decisions:

    greedy  take decision 1's top answer, then ask decision 2 given it. One decision, then the
            next from whatever the first came out with. Cheapest; cannot recover if decision 1 is wrong.
    beam    keep decision 1's top-k answers, ask decision 2 under each, pick the best product.
    exact   ask decision 2 under every decision-1 answer and pick the best product
            J(a, b) = P1(a) * P2(b | a). This is the recommended default.

With a "none of these" option, part of each parent's decision-2 mass sits on "none"; the composed
leaf distribution is renormalised over the real leaves of the parents that were considered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from s1mini.schema import Schema

CHAINS = ("exact", "greedy", "beam")


@dataclass(frozen=True)
class Temperatures:
    """Post-hoc calibration: one temperature per decision and one on the composed leaf distribution."""

    t1: float = 1.0
    t2: float = 1.0
    t_leaf: float = 1.0


@dataclass
class Choice:
    """A typed answer: the chosen value, its probability, and the whole distribution."""

    value: str | None
    prob: float
    probs: dict[str, float]


@dataclass
class Decision:
    step1: Choice  # decision 1 over its options
    step2: Choice  # decision 2 given the chosen parent; includes "none of these" when it is offered
    leaf: Choice  # composed distribution over "parent/child" leaves
    path: tuple[str, str | None]  # the final answer; the child is None when the model abstains to the parent
    confidence: float  # P1(parent) * P2(child | parent) of the final answer
    abstained: bool
    step2_rejected: bool  # decision 2 put more than half its mass on "none of these" under the chosen parent
    chain: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Composed:
    p1: np.ndarray  # [N, P]
    p2: np.ndarray  # [N, P, L] decision-2 probabilities under each parent (zero outside its options)
    p_none: np.ndarray  # [N, P]
    considered: np.ndarray  # [N, P] parents the chain looked at
    joint: np.ndarray  # [N, L] P1 * P2, zero for parents that were not considered
    leaf: np.ndarray  # [N, L] joint, temperature-scaled and renormalised


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - np.max(z, axis=axis, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=axis, keepdims=True)


def consider(p1: np.ndarray, chain: str = "exact", beam: int = 3) -> np.ndarray:
    """[N, P] which parents each chain asks decision 2 about."""
    if chain not in CHAINS:
        raise ValueError(f"chain must be one of {CHAINS}, got {chain!r}")
    if chain == "exact":
        return np.ones(p1.shape, dtype=bool)
    k = 1 if chain == "greedy" else max(1, min(int(beam), p1.shape[1]))
    top = np.argsort(-p1, axis=1, kind="stable")[:, :k]
    out = np.zeros(p1.shape, dtype=bool)
    np.put_along_axis(out, top, True, axis=1)
    return out


def compose(logits: dict[str, np.ndarray], schema: Schema, temps: Temperatures = Temperatures(),
            chain: str = "exact", beam: int = 3) -> Composed:
    """Turn raw scores (`step1` [N,P], `step2` [N,P,L], `none` [N,P]) into probabilities."""
    lp = schema.leaf_parent
    n_leaves = schema.n_leaves
    p1 = softmax(logits["step1"].astype(np.float64) / temps.t1)
    both = np.concatenate([logits["step2"], logits["none"][..., None]], axis=-1).astype(np.float64) / temps.t2
    p2_all = softmax(both)
    p2, p_none = p2_all[..., :n_leaves], p2_all[..., n_leaves]
    considered = consider(p1, chain, beam)
    own = p2[:, lp, np.arange(n_leaves)]  # [N, L] P2(leaf | its own parent)
    joint = p1[:, lp] * own * considered[:, lp]
    with np.errstate(divide="ignore"):
        scaled = np.log(joint) / temps.t_leaf
    return Composed(p1, p2, p_none, considered, joint, softmax(scaled))


def decisions(comp: Composed, schema: Schema, none_offered: np.ndarray, chain: str = "exact",
              abstain_leaf: float | None = None, abstain_parent: float | None = None) -> list[Decision]:
    """One typed `Decision` per row.

    abstain_leaf / abstain_parent: when the final answer's confidence is below `abstain_leaf` but
    its parent's probability is at least `abstain_parent`, only the parent is returned.
    """
    lp, leaf_child, leaf_names = schema.leaf_parent, schema.leaf_child, schema.leaf_names
    out = []
    for n in range(len(comp.p1)):
        best = int(comp.leaf[n].argmax())
        parent = int(lp[best])
        step1 = Choice(schema.parents[int(comp.p1[n].argmax())], float(comp.p1[n].max()),
                       {name: float(p) for name, p in zip(schema.parents, comp.p1[n])})
        kids = schema.leaves_of(parent)
        step2_probs = {leaf_child[i]: float(comp.p2[n, parent, i]) for i in kids}
        if none_offered[parent]:
            step2_probs[schema.none_label] = float(comp.p_none[n, parent])
        step2 = Choice(leaf_child[best], float(comp.p2[n, parent, best]), step2_probs)
        leaf = Choice(leaf_names[best], float(comp.leaf[n, best]),
                      {name: float(p) for name, p in zip(leaf_names, comp.leaf[n])})
        confidence = float(comp.joint[n, best])
        abstained = (abstain_leaf is not None and confidence < abstain_leaf
                     and float(comp.p1[n, parent]) >= (abstain_parent or 0.0))
        out.append(Decision(
            step1=step1, step2=step2, leaf=leaf,
            path=(schema.parents[parent], None if abstained else leaf_child[best]),
            confidence=confidence, abstained=bool(abstained),
            step2_rejected=bool(none_offered[parent] and comp.p_none[n, parent] > 0.5), chain=chain))
    return out
