"""Stacking, the cascade with its random-escalation control, calibration and the reports. Numbers only."""

import numpy as np
import pytest

from ntl import metrics
from ntl.ensemble import cascade, stack
from ntl.ensemble.postprocess import balance
from ntl.pipeline import apply_temperature, fit_temperature


def _noisy_probs(y, n_classes, signal, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(len(y), n_classes))
    z[np.arange(len(y)), y] += signal
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def toy(tax):
    rng = np.random.default_rng(0)
    y = rng.integers(0, tax.n_models, size=540)
    groups = np.repeat(np.arange(30), 18)
    return y, groups, _noisy_probs(y, tax.n_models, 1.0, 1), _noisy_probs(y, tax.n_models, 3.0, 2)


def test_combiners_return_distributions(toy):
    y, groups, weak, strong = toy
    for kind in ("geo", "lr"):
        comb = stack.make_combiner(kind).fit([weak, strong], y)
        probs = comb.predict_proba([weak, strong])
        assert probs.shape == weak.shape and np.allclose(probs.sum(1), 1.0, atol=1e-4)
        oof = stack.cross_fit(kind, [weak, strong], y, groups, n_splits=3)
        assert oof.shape == weak.shape and np.allclose(oof.sum(1), 1.0, atol=1e-4)
    assert np.array_equal(stack.cross_fit("geo", [weak], y, groups), weak)
    geo = stack.make_combiner("geo").fit([weak, strong], y)
    assert geo.weights[1] > geo.weights[0]  # the member carrying more signal gets the larger weight


def test_stack_save_load(toy, tmp_path):
    y, _, weak, strong = toy
    comb = stack.make_combiner("lr").fit([weak, strong], y)
    stack.save(tmp_path / "full.joblib", comb, ["a", "b"], "lr")
    blob = stack.load(tmp_path / "full.joblib")
    assert blob["members"] == ["a", "b"] and blob["kind"] == "lr"
    assert np.allclose(blob["combiner"].predict_proba([weak, strong]), comb.predict_proba([weak, strong]))


@pytest.mark.parametrize("kind", cascade.CONFIDENCE_KINDS)
def test_confidence_kinds(kind, toy, tax):
    _, _, weak, _ = toy
    conf = cascade.confidence(weak, kind, tax)
    assert conf.shape == (len(weak),) and (conf >= -1e-6).all() and (conf <= 1 + 1e-6).all()


def test_sibling_margin_flags_close_siblings(tax):
    a, b = (int(m) for m in tax.children(0)[:2])  # same provider
    c = int(tax.children(1)[0])  # another provider
    probs = np.full((2, tax.n_models), 1e-4)
    probs[0, [a, b]] = 0.5, 0.45
    probs[1, [a, c]] = 0.5, 0.45
    probs /= probs.sum(1, keepdims=True)
    conf = cascade.confidence(probs, "sibling_margin", tax)
    assert conf[0] < 0.1 < conf[1]
    with pytest.raises(ValueError):
        cascade.confidence(probs, "sibling_margin")


def test_cascade_curve_and_random_control(toy, tax):
    y, _, weak, strong = toy
    table = cascade.curve(weak, strong, y, "max_prob", n_points=11, tax=tax, n_random=10, seed=0)
    assert list(table["escalated"])[0] == 0.0 and list(table["escalated"])[-1] == 1.0
    fast_score = metrics.balanced_accuracy(y, weak.argmax(1))
    full_score = metrics.balanced_accuracy(y, strong.argmax(1))
    assert table["balanced_accuracy"].iloc[0] == pytest.approx(fast_score)
    assert table["balanced_accuracy"].iloc[-1] == pytest.approx(full_score)
    # at 0% and 100% there is nothing to choose, so the gate cannot differ from chance
    assert table["gain_over_random"].iloc[0] == pytest.approx(0.0)
    assert table["gain_over_random"].iloc[-1] == pytest.approx(0.0)
    # in between, random escalation sits near the straight line between the two ends
    mid = table.iloc[5]
    line = fast_score + mid["escalated"] * (full_score - fast_score)
    assert abs(mid["balanced_accuracy_random"] - line) < 0.05

    pick = cascade.choose_threshold(table, max_escalation=0.5, tolerance=0.0)
    assert pick["escalated"] <= 0.5 + 1e-9 and "mean_gain_over_random" in pick
    probs, escalate = cascade.combine(weak, strong, pick["threshold"], "max_prob", tax)
    assert escalate.mean() == pytest.approx(pick["escalated"])
    assert metrics.balanced_accuracy(y, probs.argmax(1)) == pytest.approx(pick["balanced_accuracy"])


def test_typed_decisions(toy, tax):
    y, _, _, strong = toy
    out = cascade.typed_decisions(strong[:20], tax, range(20), np.zeros(20, dtype=bool))
    assert len(out) == 20
    provider_of = {m: tax.providers[p] for m, p in zip(tax.models, tax.model_to_provider)}
    assert (out["model"].map(provider_of) == out["provider"]).all()  # step 2 stays inside step 1's answer
    assert ((out["p_model_given_provider"] > 0) & (out["p_model_given_provider"] <= 1 + 1e-6)).all()
    assert np.allclose(out["p_provider"] * out["p_model_given_provider"], out["p_model"], atol=1e-5)


def test_temperature_recovers_a_known_scale(toy):
    y, _, _, strong = toy
    sharpened = apply_temperature(strong, 0.5)  # over-confident version of the same predictions
    t_plain, t_sharp = fit_temperature(strong, y), fit_temperature(sharpened, y)
    assert t_sharp == pytest.approx(2 * t_plain, rel=0.05)
    assert metrics.nll(apply_temperature(sharpened, t_sharp), y) <= metrics.nll(sharpened, y) + 1e-9


def test_balance(toy):
    _, _, _, strong = toy
    assert balance(strong, 0.0) is strong
    skewed = strong.copy()
    skewed[:, 0] *= 5
    skewed /= skewed.sum(1, keepdims=True)
    before = np.bincount(skewed.argmax(1), minlength=skewed.shape[1]).std()
    after = np.bincount(balance(skewed, 1.0).argmax(1), minlength=skewed.shape[1]).std()
    assert after < before


def test_reports(toy, tax):
    y, _, weak, strong = toy
    rep = metrics.report(y, strong, tax)
    assert 0 <= rep["balanced_accuracy"] <= 1 and rep["provider_accuracy"] >= rep["accuracy"]
    assert set(rep["per_class_recall"]) <= set(tax.models)
    assert metrics.confusion(y, strong, tax).to_numpy().sum() == len(y)

    lp = tax.leaf_provider
    provider = tax.provider_probs(strong)
    cond = strong / provider[:, lp]
    steps = {"provider": provider, "cond": cond, "none": np.zeros_like(provider)}
    two = metrics.two_step_report(y, steps, tax)
    assert two["exact_balanced_accuracy"] == pytest.approx(rep["balanced_accuracy"])
    assert two["step1_accuracy"] == pytest.approx(float((provider.argmax(1) == lp[y]).mean()))
    assert "none_prob_wrong_provider" not in two

    none = np.full_like(provider, 0.9)
    none[np.arange(len(y)), lp[y]] = 0.1
    two = metrics.two_step_report(y, {**steps, "none": none}, tax)
    assert two["none_prob_true_provider"] == pytest.approx(0.1)
    assert two["none_prob_wrong_provider"] == pytest.approx(0.9)
    rep["two_step"] = two
    assert "two-step" in metrics.format_report("x", rep)
