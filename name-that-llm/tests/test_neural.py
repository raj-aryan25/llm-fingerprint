"""The trainer runs every head/backbone combination and saved weights reproduce predictions.

Random 2-3 layer models, a few optimisation steps on toy sentences: this checks wiring, not learning.
"""

import numpy as np
import pytest
import torch

from ntl.models.neural import NeuralTrainer, build_neural
from ntl.models.hf import load_tokenizer, resolve_layers

from conftest import toy_frame

LORA = {"r": 2, "alpha": 4, "dropout": 0.0, "target_modules": "all-linear"}


def _variants(enc: str, dec: str) -> dict[str, dict]:
    common = {"max_length": 40, "epochs": 1, "lr": 1e-3, "batch_size": 8, "device": "cpu"}
    return {
        "encoder_fixed": {**common, "backbone": enc, "head": "fixed", "layers": [0.5, 1.0]},
        "encoder_fixed_none": {**common, "backbone": enc, "head": "fixed", "none_option": True, "pooling": "mean+last"},
        "encoder_reader_joint": {**common, "backbone": enc, "head": "reader", "reader": {"mode": "joint"}},
        "encoder_reader_pairwise": {**common, "backbone": enc, "head": "reader", "batch_size": 4,
                                    "reader": {"mode": "pairwise", "max_rows": 16}},
        "decoder_lora_fixed": {**common, "backbone": dec, "head": "fixed", "keep_layers": 2, "layers": [1, 2],
                               "lora": LORA, "gradient_checkpointing": True},
        "decoder_lora_reader": {**common, "backbone": dec, "head": "reader", "keep_layers": 2, "lora": LORA,
                                "reader": {"mode": "joint"}, "grad_accum": 2},
        "decoder_frozen_fixed": {**common, "backbone": dec, "head": "fixed", "freeze_backbone": True, "pooling": "last"},
    }


@pytest.mark.parametrize("name", ["encoder_fixed", "encoder_fixed_none", "encoder_reader_joint",
                                  "encoder_reader_pairwise", "decoder_lora_fixed", "decoder_lora_reader",
                                  "decoder_frozen_fixed"])
def test_fit_predict_and_reload(name, tax, tiny_encoder, tiny_decoder):
    mcfg = _variants(tiny_encoder, tiny_decoder)[name]
    frame = toy_frame(tax, 2, seed=1)
    val = toy_frame(tax, 1, seed=2)
    y, val_y = tax.encode(frame["model"]), tax.encode(val["model"])

    trainer = NeuralTrainer(mcfg, tax, seed=0)
    best = trainer.fit(frame["text"].tolist(), y, np.ones(len(frame), dtype=np.float32),
                       val["text"].tolist(), val_y, desc=name)
    assert best["state"] is not None and 0.0 <= best["score"] <= 1.0

    probs = trainer.predict_proba(val["text"].tolist())
    assert probs.shape == (len(val), tax.n_models)
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1.0, atol=1e-4)
    steps = trainer.last_steps
    assert steps["provider"].shape == (len(val), tax.n_providers)
    assert steps["cond"].shape == (len(val), tax.n_models)
    assert np.allclose(steps["provider"].sum(1), 1.0, atol=1e-4)
    has_none = mcfg.get("none_option", mcfg["head"] == "reader")
    assert (steps["none"].max() > 0) == has_none

    if "lora" in mcfg or mcfg.get("freeze_backbone"):  # the frozen base is not part of what gets saved
        assert not any(".base_layer." in k or k.startswith("backbone.layers") for k in trainer.state()["weights"])
        assert len(trainer.model.backbone.config.to_dict()) > 0

    state = trainer.state()
    fresh = NeuralTrainer(mcfg, tax, seed=123)
    before = np.abs(fresh.predict_proba(val["text"].tolist()) - probs).max()
    fresh.load_state(state)
    after = np.abs(fresh.predict_proba(val["text"].tolist()) - probs).max()
    assert after < 1e-6 < before  # random models differ only slightly, but reloading must match exactly
    trainer.close()
    fresh.close()


def test_style_fusion_and_its_limits(tax, tiny_encoder):
    frame = toy_frame(tax, 2, seed=1)
    style = np.random.default_rng(0).normal(size=(len(frame), 5)).astype(np.float32)
    mcfg = {"backbone": tiny_encoder, "head": "fixed", "max_length": 40, "epochs": 1, "batch_size": 8, "device": "cpu"}
    trainer = NeuralTrainer(mcfg, tax, style_dim=5, seed=0)
    trainer.fit(frame["text"].tolist(), tax.encode(frame["model"]), np.ones(len(frame), dtype=np.float32), style=style)
    assert trainer.predict_proba(frame["text"].tolist()[:4], style[:4]).shape == (4, tax.n_models)
    assert trainer.state()["style_mean"].shape == (1, 5)

    with pytest.raises(ValueError, match="text only"):
        build_neural({**mcfg, "head": "reader"}, tax, 5, load_tokenizer(tiny_encoder))
    with pytest.raises(ValueError, match="head must be"):
        build_neural({**mcfg, "head": "pointer"}, tax, 0, load_tokenizer(tiny_encoder))


def test_weights_from_another_configuration_are_refused(tax, tiny_encoder):
    base = {"backbone": tiny_encoder, "max_length": 40, "device": "cpu"}
    fixed = NeuralTrainer({**base, "head": "fixed"}, tax)
    reader = NeuralTrainer({**base, "head": "reader"}, tax)
    with pytest.raises(ValueError, match="do not fit"):
        reader.load_state(fixed.state())


def test_keep_layers_shortens_the_backbone(tax, tiny_decoder):
    trainer = NeuralTrainer({"backbone": tiny_decoder, "head": "fixed", "keep_layers": 2, "layers": [1.0],
                             "device": "cpu"}, tax)
    assert trainer.model.backbone.config.num_hidden_layers == 2 and trainer.model.layers == [2]
    with torch.inference_mode():
        out = trainer.model.backbone(input_ids=torch.tensor([[1, 2, 3]]), output_hidden_states=True)
    assert len(out.hidden_states) == 3  # embeddings + 2 blocks


def test_resolve_layers():
    assert resolve_layers([0.25, 0.5, 1.0], 12) == [3, 6, 12]
    assert resolve_layers([4, 8, -1], 8) == [4, 8]
    assert resolve_layers([0.01], 6) == [1]
