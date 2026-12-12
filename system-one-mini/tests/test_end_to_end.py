"""Train -> save -> load -> decide through the CLI and the Python API, for every head.

A random 2-layer encoder and toy sentences: the point is that run directories are complete and
consistent, not that anything is learned.
"""

import json

import numpy as np
import pytest
import yaml

from s1mini import SystemOne
from s1mini.cli import main
from s1mini.decide import compose
from s1mini.runtime import read_logits

from conftest import COLUMNS, REPO, toy_frame

VARIANTS = {
    "reader": {"head": "reader", "reader": {"mode": "pairwise", "scorer_hidden": 16, "wrong_parent_rate": 1.0}},
    "joint": {"head": "reader", "reader": {"mode": "joint", "scorer_hidden": 16}},
    "fixed": {"head": "fixed"},
    "flat": {"head": "flat"},
}


@pytest.fixture(scope="module")
def project(tmp_path_factory, schema, tiny_encoder):
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    (root / "data").mkdir()
    toy_frame(schema, 12, seed=0).to_csv(root / "data" / "train.csv", index=False)
    toy_frame(schema, 3, seed=1).to_csv(root / "data" / "extra.csv", index=False)
    base = {
        "task": str(REPO / "tasks" / "example_support_routing.yaml"),
        "data": {"train": "data/train.csv", "columns": COLUMNS, "val_fraction": 0.34, "calib_fraction": 0.5},
        "train": {"epochs": 1, "lr": 1e-3, "head_lr": 1e-2, "batch_size": 8, "seed": 0, "device": "cpu"},
        "decide": {"chain": "exact", "beam": 2},
    }
    configs = {}
    for name, model in VARIANTS.items():
        cfg = {**base, "model": {"backbone": tiny_encoder, "max_state_tokens": 32, **model}, "output": f"runs/{name}"}
        path = root / "configs" / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        configs[name] = str(path)
    for name in VARIANTS:
        main(["train", "--config", configs[name]])
    return root, configs


@pytest.mark.parametrize("name", list(VARIANTS))
def test_run_directory_is_complete(name, project, schema):
    root, _ = project
    run = root / "runs" / name
    for item in ("encoder/config.json", "head.pt", "schema.yaml", "config.yaml", "calibration.json", "metrics.json"):
        assert (run / item).exists(), item
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["head"] == VARIANTS[name]["head"]
    for part in ("uncalibrated", "calibrated"):
        assert set(metrics[part]["chains"]) == {"exact", "greedy", "beam"}
        assert {"accuracy", "balanced_accuracy", "nll", "ece", "brier", "aurc"} <= set(metrics[part]["leaf"])
    assert ("none" in metrics["calibrated"]) == (metrics["head"] == "reader")
    assert ("order_flip_rate" in metrics) == (name == "joint")
    expected_passes = 16.0 if name == "reader" else 1.0  # 4 + (3+1) + (4+1) + (2+1) options, one pass each
    assert metrics["cost"]["sequences_per_state_exact"] == expected_passes
    temps = json.loads((run / "calibration.json").read_text())
    assert all(t > 0 for t in temps.values())
    if name == "flat":
        assert temps["t1"] == 1.0 and temps["t2"] == 1.0
    assert metrics["training"]["history"][0]["loss_step1"] > 0
    assert (metrics["training"]["history"][0]["loss_none"] > 0) == (metrics["head"] == "reader")


@pytest.mark.parametrize("name", list(VARIANTS))
def test_loaded_model_decides(name, project, schema):
    root, _ = project
    s1 = SystemOne.load(root / "runs" / name, device="cpu")
    states = list(toy_frame(schema, 1, seed=4)["message"])
    exact = s1.decide_batch(states)
    assert len(exact) == len(states)
    for d in exact:
        assert d.chain == "exact" and d.path[0] in schema.parents and not d.abstained
        assert d.path[1] in schema.children[schema.parents.index(d.path[0])]
        assert d.leaf.value == f"{d.path[0]}/{d.path[1]}"
        assert np.isclose(sum(d.step1.probs.values()), 1.0, atol=1e-5)
        assert np.isclose(sum(d.step2.probs.values()), 1.0, atol=1e-5)  # includes "none of these" when offered
        assert np.isclose(sum(d.leaf.probs.values()), 1.0, atol=1e-5)
        assert 0.0 < d.confidence <= 1.0 + 1e-9
        has_none = "none of these" in d.step2.probs
        assert has_none == (VARIANTS[name]["head"] == "reader" and d.path[0] != "spam")

    # greedy: the final parent is decision 1's top answer, and decision 2 was asked given it
    for d in s1.decide_batch(states, chain="greedy"):
        assert d.chain == "greedy" and d.path[0] == d.step1.value
    assert all(d.chain == "beam" for d in s1.decide_batch(states, chain="beam", beam=2))

    # single-state API agrees with the batch, and loading twice gives the same answers
    single = s1.decide(states[0])
    assert single.path == exact[0].path and np.isclose(single.confidence, exact[0].confidence, atol=1e-6)
    again = SystemOne.load(root / "runs" / name, device="cpu").decide(states[0])
    assert again.path == single.path and np.isclose(again.confidence, single.confidence, atol=1e-6)
    raw = s1.decide(states[0], calibrated=False)
    assert raw.path[0] in schema.parents


def test_two_pass_chains_match_the_full_read(project, schema):
    """For the pairwise reader, reading only what a chain needs must not change its answer."""
    root, _ = project
    s1 = SystemOne.load(root / "runs" / "reader", device="cpu")
    states = list(toy_frame(schema, 2, seed=6)["message"])
    full = read_logits(s1.model, s1.codec, s1.codec.encode(states))
    for chain in ("greedy", "beam"):
        from_full = compose(full, schema, s1.temps, chain, 2)
        from_two_pass = compose(s1.scores(states, chain, 2), schema, s1.temps, chain, 2)
        assert np.allclose(from_full.leaf, from_two_pass.leaf, atol=1e-5)
        assert np.array_equal(from_full.considered, from_two_pass.considered)


def test_abstain_setting_is_honoured(project, schema):
    root, _ = project
    s1 = SystemOne.load(root / "runs" / "fixed", device="cpu")
    s1.abstain_leaf, s1.abstain_parent = 1.1, 0.0  # no answer can be this confident
    d = s1.decide("The refund was for one of them.")
    assert d.abstained and d.path[1] is None and d.path[0] in schema.parents


def test_cli_eval_decide_baseline_compare(project, schema, capsys, tmp_path):
    root, configs = project
    out = tmp_path / "eval.json"
    main(["eval", "--run", str(root / "runs" / "reader"), "--data", str(root / "data" / "extra.csv"), "--out", str(out)])
    assert json.loads(out.read_text())["calibrated"]["n"] == 3 * schema.n_leaves
    assert "chains (balanced_acc)" in capsys.readouterr().out

    main(["decide", "--run", str(root / "runs" / "joint"), "--state", "The refund was for one of them.", "--chain", "greedy"])
    decision = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert decision["chain"] == "greedy" and len(decision["leaf"]["probs"]) == 3 and decision["path"][0] in schema.parents

    states = tmp_path / "states.txt"
    states.write_text("First message here.\n\nSecond one of them.\n")
    main(["decide", "--run", str(root / "runs" / "flat"), "--file", str(states), "--full"])
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2 and len(lines[0]["leaf"]["probs"]) == schema.n_leaves

    main(["baseline", "--config", configs["flat"]])
    baseline = json.loads((root / "runs" / "support-routing-baseline" / "metrics.json").read_text())
    assert baseline["head"] == "tfidf+lr" and 0 <= baseline["calibrated"]["leaf"]["balanced_accuracy"] <= 1
    capsys.readouterr()

    main(["compare"] + [str(root / "runs" / n) for n in (*VARIANTS, "support-routing-baseline", "missing")])
    table = capsys.readouterr().out
    assert "skipping" in table and "reader/pairwise" in table and "reader/joint" in table and "tfidf+lr" in table
    assert len([line for line in table.splitlines() if line.strip()]) == 1 + 1 + 5  # skip note, header, five runs


def test_override_and_split_without_groups(project, schema, tmp_path):
    """`--set` reaches nested keys, and data without a group column still splits."""
    root, configs = project
    main(["train", "--config", configs["flat"], "--set", "data.columns.group=null", "--set", "output=runs/flat_nogroup",
          "--set", "train.epochs=0.5"])
    metrics = json.loads((root / "runs" / "flat_nogroup" / "metrics.json").read_text())
    assert metrics["calibrated"]["n"] > 0 and len(metrics["training"]["history"]) == 1
