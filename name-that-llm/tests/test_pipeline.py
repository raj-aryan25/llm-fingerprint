"""End-to-end wiring: train -> stack -> predict -> report through the CLI, for every pathway.

Toy rows and random 2-3 layer models. The point is that every file gets written and read back in
the right shape; the scores are noise.
"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from ntl.cli import main

from conftest import REPO, toy_frame


@pytest.fixture(scope="module")
def project(tmp_path_factory, tax, tiny_encoder, tiny_decoder):
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    (root / "data").mkdir()
    toy_frame(tax, 6, seed=0).to_csv(root / "data" / "train.csv", index=False)
    test = toy_frame(tax, 2, seed=3, prefix="t")
    test[["id", "text"]].to_csv(root / "data" / "test.csv", index=False)
    test[["id", "model"]].to_csv(root / "data" / "test_labels.csv", index=False)
    toy_frame(tax, 2, seed=9, prefix="x").drop(columns=["id"]).to_parquet(root / "data" / "pool.parquet", index=False)

    neural = {"type": "neural", "max_length": 40, "epochs": 1, "lr": 1e-3, "batch_size": 8, "device": "cpu"}
    lora = {"r": 2, "alpha": 4, "dropout": 0.0, "target_modules": "all-linear"}
    cfg = {
        "seed": 1,
        "paths": {"train": "data/train.csv", "test": "data/test.csv", "pool": ["data/pool.parquet"],
                  "taxonomy": str(REPO / "configs" / "taxonomy.yaml"), "artifacts": "artifacts/run"},
        "cv": {"n_splits": 2, "seed": 1},
        "pool": {"weight": 0.5, "min_words": 5, "max_words": 400, "max_per_label": 50},
        "features": {"stylometry": {"n_jobs": 1},
                     "lm": {"model": tiny_decoder, "layers": [0.5, 1.0], "max_length": 40, "batch_size": 8}},
        "members": {
            "tfidf_lr": {"type": "ngram_linear", "tier": "fast",
                         "views": [{"name": "word", "analyzer": "word", "ngram_range": [1, 1], "max_features": 3000}],
                         "clf": {"kind": "lr", "C": 10, "max_iter": 200}},
            "style_gbm": {"type": "dense", "tier": "fast", "features": ["stylometry", "surprisal"],
                          "clf": {"kind": "gbm", "n_estimators": 5, "min_child_samples": 2}},
            "lm_probe": {"type": "dense", "tier": "fast", "features": ["lm_emb"],
                         "clf": {"kind": "lr", "C": 0.05, "max_iter": 100}},
            "s1_encoder": {**neural, "head": "fixed", "tier": "fast", "backbone": tiny_encoder, "layers": [0.5, 1.0],
                           "style_features": ["stylometry"], "pretrain": {"epochs": 1, "lr": 1e-3}},
            "s1_reader": {**neural, "head": "reader", "tier": "fast", "backbone": tiny_encoder,
                          "reader": {"mode": "joint"}, "pretrain": {"epochs": 1, "lr": 1e-3}},
            "s1_pairwise": {**neural, "head": "reader", "tier": "fast", "backbone": tiny_encoder, "batch_size": 4,
                            "reader": {"mode": "pairwise", "max_rows": 32}},
            "llm_lora": {**neural, "head": "fixed", "tier": "slow", "backbone": tiny_decoder, "keep_layers": 2,
                         "layers": [1, 2], "lora": lora, "gradient_checkpointing": True, "predict_folds": [0]},
            "llm_reader": {**neural, "head": "reader", "tier": "slow", "backbone": tiny_decoder, "keep_layers": 2,
                           "lora": lora, "reader": {"mode": "joint"}},
        },
        "pathways": {
            "fixed": ["tfidf_lr", "style_gbm", "lm_probe", "s1_encoder", "llm_lora"],
            "reader": ["tfidf_lr", "style_gbm", "lm_probe", "s1_reader", "llm_reader"],
            "reader_pairwise": ["tfidf_lr", "s1_pairwise", "llm_reader"],
            "classical": ["tfidf_lr", "style_gbm"],
            "not_configured": ["no_such_member"],
        },
        "stack": {"kind": "auto", "C": 0.3},
        "cascade": {"confidence": "sibling_margin", "tolerance": 0.003},
        "postprocess": {"balance": 0.0},
    }
    path = root / "configs" / "toy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return root, str(path)


def test_full_run_through_the_cli(project, tax, capsys):
    root, config = project
    art = root / "artifacts" / "run"
    n_train, n_test = 6 * tax.n_models, 2 * tax.n_models

    # ---- train one pathway, then the rest; shared members are not retrained
    main(["train", "--config", config, "--pathway", "fixed"])
    trained = sorted(p.name for p in (art / "members").iterdir())
    assert trained == ["llm_lora", "lm_probe", "s1_encoder", "style_gbm", "tfidf_lr"]
    stamp = (art / "members" / "tfidf_lr" / "oof.npy").stat().st_mtime_ns
    main(["train", "--config", config, "--resume"])
    assert (art / "members" / "tfidf_lr" / "oof.npy").stat().st_mtime_ns == stamp
    out = capsys.readouterr().out
    assert "already trained, skipped" in out and "pre-training on" in out

    for name in ("tfidf_lr", "style_gbm", "lm_probe", "s1_encoder", "s1_reader", "s1_pairwise", "llm_lora", "llm_reader"):
        member = art / "members" / name
        oof, test = np.load(member / "oof.npy"), np.load(member / "test.npy")
        assert oof.shape == (n_train, tax.n_models) and test.shape == (n_test, tax.n_models)
        assert np.allclose(oof.sum(1), 1.0, atol=1e-3) and np.allclose(test.sum(1), 1.0, atol=1e-3)
        meta = json.loads((member / "meta.json").read_text())
        assert meta["n_folds"] == 2 and meta["temperature"] > 0
        assert (member / "fold0").is_dir() and (member / "fold1").is_dir()
        if meta["type"] == "neural":
            steps = np.load(member / "oof_steps.npz")
            assert steps["provider"].shape == (n_train, tax.n_providers)
            assert {"greedy_balanced_accuracy", "exact_balanced_accuracy"} <= set(meta["report"]["two_step"])
            assert meta["head"] in ("fixed", "reader")
            assert ("none_prob_wrong_provider" in meta["report"]["two_step"]) == (meta["head"] == "reader")
        else:
            assert meta["head"] is None and not (member / "oof_steps.npz").exists()
    assert json.loads((art / "members" / "s1_pairwise" / "meta.json").read_text())["reader_mode"] == "pairwise"

    # ---- stack every pathway
    main(["stack", "--config", config])
    out = capsys.readouterr().out
    summary = json.loads((art / "summary.json").read_text())
    assert set(summary["pathways"]) == {"fixed", "reader", "reader_pairwise", "classical"}
    assert summary["best_pathway"] in summary["pathways"]
    assert "none of its members are trained yet" in out  # the pathway naming an unconfigured member
    for pathway in ("fixed", "reader", "reader_pairwise"):
        stack_dir = art / "stack" / pathway
        assert np.load(stack_dir / "full_oof.npy").shape == (n_train, tax.n_models)
        assert np.load(stack_dir / "full_test.npy").shape == (n_test, tax.n_models)
        curve = pd.read_csv(stack_dir / "cascade_curve.csv")
        assert {"escalated", "balanced_accuracy", "balanced_accuracy_random", "gain_over_random"} <= set(curve)
        cascade = json.loads((stack_dir / "cascade.json").read_text())
        assert cascade["confidence"] == "sibling_margin"
        assert summary["pathways"][pathway]["cascade"]["escalated"] == cascade["escalated"]
    assert not (art / "stack" / "classical" / "cascade.json").exists()  # no slow tier, so nothing to escalate to
    assert "vs random" in out and "best pathway" in out
    members = pd.read_csv(art / "comparison_members.csv")
    assert set(members["head"]) == {"-", "fixed", "reader/joint", "reader/pairwise"}
    assert len(pd.read_csv(art / "comparison_pathways.csv")) == 4

    # ---- predict with each pathway, both modes
    labels = str(root / "data" / "test_labels.csv")
    for pathway, mode in (("fixed", "cascade"), ("reader", "full"), ("reader_pairwise", "cascade"), ("classical", "cascade")):
        out_path = root / f"submission_{pathway}.parquet"
        decisions = root / f"decisions_{pathway}.parquet"
        main(["predict", "--config", config, "--pathway", pathway, "--mode", mode, "--out", str(out_path),
              "--decisions", str(decisions), "--labels", labels, "--threshold", "0.5"])
        sub = pd.read_parquet(out_path)
        assert list(sub.columns) == ["id", "model"] and len(sub) == n_test
        assert set(sub["model"]) <= set(tax.models)
        assert list(sub["id"]) == list(pd.read_csv(root / "data" / "test.csv")["id"])
        dec = pd.read_parquet(decisions)
        assert len(dec) == n_test and ("escalated_to_llm" in dec.columns) == (mode == "cascade" and pathway != "classical")
    out = capsys.readouterr().out
    assert "passages escalated to the LLM tier" in out and "no cascade was fitted" in out

    main(["predict", "--config", config, "--out", str(root / "best.parquet")])  # defaults to the best pathway
    assert f"pathway: {summary['best_pathway']}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="has not been stacked"):
        main(["predict", "--config", config, "--pathway", "both"])

    # ---- report
    main(["report", "--config", config, "--confusion"])
    out = capsys.readouterr().out
    assert "two-step:" in out and "reader:full" in out
    assert pd.read_csv(art / "stack" / "reader" / "confusion_full.csv", index_col=0).to_numpy().sum() == n_train


def test_stale_predictions_are_not_stacked(project, tax, capsys):
    """A member trained on a different training set must be left out, not silently mixed in."""
    root, config = project
    main(["report", "--config", config, "--set", "debug.max_prompts=4"])
    out = capsys.readouterr().out
    assert "covers a different training set" in out or "cover a different training set" in out


def test_unknown_names_are_reported(project):
    _, config = project
    with pytest.raises(SystemExit, match="unknown pathway"):
        main(["train", "--config", config, "--pathway", "nope"])
    with pytest.raises(ValueError, match="unknown members"):
        main(["train", "--config", config, "--members", "nope"])


def test_run_without_a_test_file(project, tax, capsys):
    """Train-only use (as in configs/smoke.yaml): no test file, a slice of the prompts, one pathway."""
    root, config = project
    overrides = ["--set", "paths.test=null", "--set", "paths.artifacts=artifacts/train_only",
                 "--set", "debug.max_prompts=4", "--set", "paths.pool=[]"]
    main(["run", "--config", config, "--pathway", "classical", *overrides])
    out = capsys.readouterr().out
    assert "skipped predict" in out and f"train: {4 * tax.n_models} passages, 4 prompts" in out
    art = root / "artifacts" / "train_only"
    assert np.load(art / "members" / "tfidf_lr" / "oof.npy").shape == (4 * tax.n_models, tax.n_models)
    assert np.load(art / "members" / "tfidf_lr" / "test.npy").shape == (0, tax.n_models)
    assert not (art / "members" / "s1_encoder").exists()  # not part of the pathway
    summary = json.loads((art / "summary.json").read_text())
    assert list(summary["pathways"]) == ["classical"] and "cascade" not in summary["pathways"]["classical"]
    assert not (art / "stack" / "classical" / "full_test.npy").exists()
