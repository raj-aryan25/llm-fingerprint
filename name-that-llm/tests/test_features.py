"""Stylometry, n-gram views, LM features, config loading and data handling."""

import numpy as np
import pandas as pd
import pytest

from ntl.config import load_config
from ntl.cv import make_folds
from ntl.data import class_balanced_weights, light_clean, load_pool, load_train
from ntl.features import stylometry
from ntl.features.lm import SURPRISAL_NAMES, LMFeaturizer
from ntl.features.ngrams import NgramViews, distort, edge_text
from ntl.features.store import FeatureStore

from conftest import REPO, toy_frame

TEXT = ("The committee — after weeks of debate — finally agreed. \"It's not perfect,\" she said; "
        "however, it works!\n\n1. First point\n2. Second point: costs fell by 12.5% in 2024.")


def test_stylometry_is_fixed_width_and_finite():
    feats = stylometry.extract_one(TEXT)
    assert list(feats) == stylometry.FEATURE_NAMES
    X = stylometry.extract([TEXT, "", "word", "A?"], n_jobs=1)
    assert X.shape == (4, len(stylometry.FEATURE_NAMES)) and np.isfinite(X).all()
    assert np.array_equal(X, stylometry.extract([TEXT, "", "word", "A?"], n_jobs=2, chunk=2))


def test_distortion_hides_topic_but_keeps_shape():
    keep = {"the", "of"}
    masked = distort("The Parliament of Fowls, 1382!", keep, "dvma")
    assert len(masked) == len("The Parliament of Fowls, 1382!")
    assert "Parliament" not in masked and "The" in masked and "####" in masked and masked.endswith("!")
    assert distort("the running dogs", keep, "suffix").startswith("the ")
    assert edge_text("a b c d e f", 2) == "^ a b ~ e f $"
    assert edge_text("a b", 2) == "^ a b $"


def test_ngram_views(tax):
    frame = toy_frame(tax, 2)
    views = NgramViews([
        {"name": "char", "analyzer": "char", "ngram_range": [1, 3], "max_features": 500},
        {"name": "masked", "analyzer": "word", "ngram_range": [1, 2], "distort": {"mode": "suffix", "top_k": 20}},
        {"name": "edges", "analyzer": "word", "ngram_range": [1, 2], "edges": 4},
    ])
    X = views.fit_transform(frame["text"].tolist())
    assert X.shape[0] == len(frame) and X.shape[1] > 0
    assert views.transform(frame["text"].tolist()[:3]).shape == (3, X.shape[1])


def test_lm_features_and_cache(tiny_decoder, tmp_path):
    texts = ["The quick brown fox. It was there!", "Some other words of it.", "x"]
    lm = LMFeaturizer(tiny_decoder, layers=[0.5, 1.0], max_length=32, batch_size=2, device="cpu")
    X = lm.compute(texts)
    assert X.shape == (3, len(SURPRISAL_NAMES) + 2 * 32) and np.isfinite(X).all()
    assert (X[2, :len(SURPRISAL_NAMES)] == 0).all()  # too short to have a surprisal profile

    cfg = load_config(REPO / "configs" / "default.yaml",
                      [f"features.lm={{model: {tiny_decoder}, layers: [0.5, 1.0], max_length: 32, batch_size: 2}}",
                       "features.stylometry.n_jobs=1"])
    store = FeatureStore(cfg, tmp_path / "features")
    both = store.concat(["stylometry", "surprisal", "lm_emb"], texts)
    assert both.shape == (3, len(stylometry.FEATURE_NAMES) + X.shape[1])
    again = FeatureStore(cfg, tmp_path / "features")  # a second store reads the cache from disk
    again._lm_cache().compute = None  # computing anything now would fail
    assert np.allclose(again.concat(["surprisal", "lm_emb"], texts[::-1]), both[::-1, len(stylometry.FEATURE_NAMES):],
                       atol=1e-2)
    with pytest.raises(KeyError):
        store.get("nope", texts)


def test_config_inheritance_and_overrides():
    cfg = load_config(REPO / "configs" / "smoke.yaml", ["cv.n_splits=2", "members.llm_lora=null"])
    assert cfg.cv.n_splits == 2 and "llm_lora" not in cfg.members
    assert cfg.members.s1_reader.head == "reader" and cfg.members.s1_reader.reader.mode == "joint"  # inherited
    assert cfg.members.s1_reader.backbone == "jhu-clsp/ettin-encoder-17m"  # overridden
    assert cfg.get_path("debug.max_prompts") == 30 and cfg.get_path("no.such.key", 7) == 7
    default = load_config(REPO / "configs" / "default.yaml")
    for members in default.pathways.values():
        assert set(members) <= set(default.members)
    kaggle = load_config(REPO / "configs" / "kaggle.yaml")
    backbones = {m["backbone"] for m in kaggle.members.values() if "backbone" in m} | {kaggle.features.lm.model}
    assert backbones <= set(kaggle.model_map)  # every model the offline run loads has a local path


def test_data_loading_and_folds(tax, tmp_path):
    assert light_clean("**Whole passage in bold.**\r\n") == "Whole passage in bold."
    assert light_clean("**Only** the start is bold.") == "**Only** the start is bold."

    frame = toy_frame(tax, 6)
    frame.to_csv(tmp_path / "train.csv", index=False)
    train = load_train(tmp_path / "train.csv", tax)
    assert (train["y_provider"].to_numpy() == tax.leaf_provider[train["y"].to_numpy()]).all()
    folds = make_folds(train, n_splits=3, seed=0)
    assert train.groupby("prompt_id")["id"].count().eq(tax.n_models).all()
    assert (pd.Series(folds).groupby(train["prompt_id"].to_numpy()).nunique() == 1).all()  # prompts never split

    pool = pd.concat([toy_frame(tax, 2, seed=5, prefix="x"), frame.head(3)], ignore_index=True)
    pool.loc[0, "model"] = "some-unlisted-model"
    pool.drop(columns=["id"]).to_parquet(tmp_path / "pool.parquet", index=False)
    loaded = load_pool([tmp_path / "pool.parquet"], tax, exclude_texts=list(train["text"]), min_words=5, weight=0.5)
    assert len(loaded) == 2 * tax.n_models - 1  # the unknown label and the three train duplicates are gone
    assert loaded["prompt_id"].str.startswith("pool_").all() and (loaded["weight"] == 0.5).all()

    weights = class_balanced_weights(pd.concat([train, loaded], ignore_index=True), tax.n_models)
    per_class = np.bincount(pd.concat([train, loaded])["y"], weights=weights, minlength=tax.n_models)
    assert np.allclose(per_class, per_class[0], rtol=1e-4) and weights.mean() == pytest.approx(1.0, rel=1e-4)
