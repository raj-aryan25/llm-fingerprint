"""Composition, chains, typed decisions, calibration and metrics. Numbers only, no model."""

import numpy as np
import pytest

from s1mini import calibrate
from s1mini.codec import Layout
from s1mini.decide import compose, consider, decisions

NEG = -np.inf


def _logits(schema, step1, step2_by_parent, none):
    """One row of raw scores from per-parent lists."""
    step2 = np.full((1, schema.n_parents, schema.n_leaves), NEG)
    for a, scores in enumerate(step2_by_parent):
        step2[0, a, schema.leaves_of(a)] = scores
    return {"step1": np.array([step1], dtype=float), "step2": step2, "none": np.array([none], dtype=float)}


def test_exact_composition_matches_the_formula(schema):
    logits = _logits(schema, [1.0, 0.5, 0.0, -1.0], [[2, 0, 0], [0, 1, 0, 0], [0, 0], [0]], [NEG] * 4)
    comp = compose(logits, schema)
    p1 = np.exp(logits["step1"][0]) / np.exp(logits["step1"][0]).sum()
    assert np.allclose(comp.p1[0], p1)
    billing = np.exp([2, 0, 0]) / np.exp([2, 0, 0]).sum()
    assert np.allclose(comp.joint[0, :3], p1[0] * billing)
    assert np.isclose(comp.joint[0, 9], p1[3])  # an only child takes its parent's whole mass
    assert np.isclose(comp.joint.sum(), 1.0) and np.allclose(comp.leaf, comp.joint)  # no "none": already normalised
    assert np.allclose(comp.p_none, 0.0)


def test_none_lets_the_exact_chain_recover_from_a_wrong_first_step(schema):
    """Decision 1 slightly prefers billing, but billing's decision 2 says "none" while technical's is sure."""
    logits = _logits(schema, [0.3, 0.0, -5.0, -5.0],
                     [[0, 0, 0], [6, 0, 0, 0], [0, 0], [0]], [6.0, -6.0, 0.0, NEG])
    layout = Layout(schema)
    exact, greedy, beam = (compose(logits, schema, chain=c, beam=2) for c in ("exact", "greedy", "beam"))
    assert greedy.considered[0].tolist() == [True, False, False, False]
    assert beam.considered[0].tolist() == [True, True, False, False]
    assert schema.leaf_parent[greedy.leaf[0].argmax()] == 0  # greedy is stuck under billing
    assert exact.leaf[0].argmax() == 3 and beam.leaf[0].argmax() == 3  # technical/outage
    assert exact.joint.sum() < 1 and np.isclose(exact.leaf.sum(), 1.0)  # "none" mass removed by renormalising

    d_greedy = decisions(greedy, schema, layout.none_offered, "greedy")[0]
    d_exact = decisions(exact, schema, layout.none_offered, "exact")[0]
    assert d_greedy.path[0] == "billing" and d_greedy.step2_rejected and d_greedy.chain == "greedy"
    assert d_exact.path == ("technical", "outage") and not d_exact.step2_rejected
    assert d_exact.step1.value == "billing"  # decision 1 on its own still says billing; the composition overrules it
    assert "none of these" in d_exact.step2.probs and set(d_exact.step2.probs) - {"none of these"} == {"outage", "bug", "how-to", "other"}
    assert np.isclose(sum(d_exact.step1.probs.values()), 1.0) and np.isclose(sum(d_exact.leaf.probs.values()), 1.0)
    assert np.isclose(d_exact.confidence, exact.joint[0, 3]) and d_exact.leaf.value == "technical/outage"
    assert d_exact.to_dict()["path"] == ("technical", "outage")


def test_abstaining_to_the_parent(schema):
    logits = _logits(schema, [4.0, 0.0, 0.0, 0.0], [[0.1, 0.0, 0.0], [0, 0, 0, 0], [0, 0], [0]], [NEG] * 4)
    comp = compose(logits, schema)
    layout = Layout(schema, none_option=False)
    sure = decisions(comp, schema, layout.none_offered)[0]
    assert not sure.abstained and sure.path == ("billing", "refund")
    unsure = decisions(comp, schema, layout.none_offered, abstain_leaf=0.6, abstain_parent=0.8)[0]
    assert unsure.abstained and unsure.path == ("billing", None)  # parent is clear, the leaf is not
    strict = decisions(comp, schema, layout.none_offered, abstain_leaf=0.6, abstain_parent=0.99)[0]
    assert not strict.abstained


def test_consider():
    p1 = np.array([[0.1, 0.6, 0.3], [0.5, 0.2, 0.3]])
    assert consider(p1, "exact").all()
    assert consider(p1, "greedy").tolist() == [[False, True, False], [True, False, False]]
    assert consider(p1, "beam", 2).tolist() == [[False, True, True], [True, False, True]]
    assert consider(p1, "beam", 9).all()
    with pytest.raises(ValueError):
        consider(p1, "random")


def _toy_scores(schema, n=600, signal=2.0, scale=1.0, seed=0):
    """Scores whose correct temperature is `scale`: sample labels from softmax(z), then report z * scale."""
    rng = np.random.default_rng(seed)
    lp = schema.leaf_parent
    z1 = rng.normal(size=(n, schema.n_parents)) * signal
    z2 = np.where(schema.mask[None], rng.normal(size=(n, schema.n_parents, schema.n_leaves)) * signal, NEG)
    none = np.full((n, schema.n_parents), NEG)
    clean = compose({"step1": z1, "step2": z2, "none": none}, schema)
    y = np.array([rng.choice(schema.n_leaves, p=row) for row in clean.leaf])
    return {"step1": z1 * scale, "step2": z2 * scale, "none": none}, y, lp


def test_temperatures_recover_a_known_scale(schema):
    logits, y, _ = _toy_scores(schema, n=4000, scale=3.0)
    temps = calibrate.fit_temperatures(logits, y, schema, "reader")
    assert temps.t1 == pytest.approx(3.0, rel=0.15) and temps.t2 == pytest.approx(3.0, rel=0.15)
    assert temps.t_leaf == pytest.approx(1.0, rel=0.15)  # nothing left to fix once both steps are calibrated
    before = calibrate.evaluate(logits, y, schema)
    after = calibrate.evaluate(logits, y, schema, temps)
    assert after["leaf"]["nll"] < before["leaf"]["nll"] and after["leaf"]["ece"] < before["leaf"]["ece"]
    # T1 and T2 are fitted separately, so they reweight the two steps a little and a few answers may move
    assert abs(after["leaf"]["accuracy"] - before["leaf"]["accuracy"]) < 0.02

    flat = calibrate.fit_temperatures(logits, y, schema, "flat")
    assert flat.t1 == 1.0 and flat.t2 == 1.0 and flat.t_leaf == pytest.approx(3.0, rel=0.15)


def test_step2_temperature_uses_the_none_target(schema):
    logits, y, lp = _toy_scores(schema, n=500, seed=1)
    offered = Layout(schema).none_offered
    logits["none"] = np.where(offered[None], 0.0, NEG) * np.ones((len(y), 1))
    temps = calibrate.fit_temperatures(logits, y, schema, "reader")
    assert all(np.isfinite(t) and t > 0 for t in (temps.t1, temps.t2, temps.t_leaf))
    report = calibrate.evaluate(logits, y, schema, temps)
    assert set(report["none"]) == {"mean_prob_under_true_parent", "mean_prob_under_wrong_parent"}
    assert set(report["chains"]) == {"exact", "greedy", "beam"}
    assert report["chains"]["greedy"]["accuracy"] <= report["chains"]["exact"]["accuracy"] + 0.05
    assert report["step2_given_true_parent"]["n"] == int((lp[y] != 3).sum())  # "spam" has nothing to choose


def test_metrics_on_known_values():
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    assert calibrate.brier(perfect, y) == 0.0 and calibrate.ece(perfect, y) == 0.0 and calibrate.aurc(perfect, y) == 0.0
    assert calibrate.accuracy(y, perfect.argmax(1)) == 1.0
    uniform = np.full((4, 3), 1 / 3)
    assert calibrate.nll(uniform, y) == pytest.approx(np.log(3)) and calibrate.brier(uniform, y) == pytest.approx(2 / 3)
    wrong = np.eye(3)[[1, 1, 2, 0]]  # first answer wrong and fully confident
    assert calibrate.brier(wrong, y) == pytest.approx(0.5) and calibrate.ece(wrong, y) == pytest.approx(0.25)
    assert calibrate.balanced_accuracy(y, wrong.argmax(1)) == pytest.approx((0.5 + 1 + 1) / 3)
    # confident-and-right first, then the mistake: risk-coverage area is lower than with the mistake ranked first
    probs_good = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9], [0.3, 0.4, 0.3]])
    probs_bad = np.array([[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4], [0.05, 0.9, 0.05]])
    assert calibrate.aurc(probs_good, y) < calibrate.aurc(probs_bad, y)
