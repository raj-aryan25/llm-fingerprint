"""Option-reader pathway: question layout, where the model reads, and the scores it returns."""

import numpy as np
import pytest
import torch

from ntl.models.hf import load_tokenizer
from ntl.models.hier import hier_loss
from ntl.models.reader import OptionReader, ReaderCodec, ReaderSpec


def _mcfg(backbone, mode="joint", **extra):
    return {"backbone": backbone, "head": "reader", "max_length": 32, "layers": [1.0], "device": "cpu",
            "reader": {"mode": mode, "scorer_hidden": 16, **extra.pop("reader", {})}, **extra}


def test_spec_layout(tax):
    spec = ReaderSpec(tax, {})
    multi = [p for p in range(tax.n_providers) if len(tax.children(p)) > 1]
    assert len(spec.questions) == 1 + len(multi)
    assert [spec.slots[s].index for s in spec.questions[0].slots] == list(range(tax.n_providers))
    # single-model providers are not asked a second question
    assert sorted(spec.free_leaves) == sorted(int(tax.children(p)[0]) for p in range(tax.n_providers) if p not in multi)
    for q in spec.questions[1:]:
        kinds = [spec.slots[s].kind for s in q.slots]
        assert kinds[-1] == "none" and set(kinds[:-1]) == {"leaf"}
        assert [spec.slots[s].index for s in q.slots[:-1]] == list(tax.children(q.provider))
    # every model is either an option somewhere or certain given its provider
    covered = {spec.slots[s].index for s in spec.slots_of("leaf")} | set(spec.free_leaves)
    assert covered == set(range(tax.n_models))


def test_spec_variants(tax):
    no_none = ReaderSpec(tax, {"none_option": False})
    assert not no_none.slots_of("none")
    ask_all = ReaderSpec(tax, {"none_option": True, "skip_single_child": False})
    assert len(ask_all.questions) == 1 + tax.n_providers and not ask_all.free_leaves
    described = ReaderSpec(tax, {"reader": {"descriptions": {"openai": "OpenAI (GPT family)"}}})
    assert described.slots[0].label == "OpenAI (GPT family)"
    assert "OpenAI (GPT family)" in described.questions[1].text


@pytest.mark.parametrize("kind", ["encoder", "decoder"])
def test_joint_layout_reads_at_each_option(kind, tax, tiny_encoder, tiny_decoder):
    backbone = tiny_encoder if kind == "encoder" else tiny_decoder
    tok = load_tokenizer(backbone)
    spec = ReaderSpec(tax, {})
    codec = ReaderCodec(tok, spec, _mcfg(backbone))
    assert codec.encoder == (kind == "encoder")
    ids = codec.encode(["The quick brown fox. It was there!", "Some other words of it."])

    for rng in (None, np.random.default_rng(0)):
        batch = codec.collate(ids, np.array([0, 1]), None if rng is None else np.array([0, 5]), rng)
        assert batch["input_ids"].shape[0] == 2 and batch["asked"] is None
        assert batch["read_pos"].shape == (2 * spec.n_slots,)
        for row, pos, slot in zip(batch["read_row"], batch["read_pos"], batch["read_slot"]):
            seq = batch["input_ids"][row].tolist()
            end = int(pos) + 1
            option = codec.opt_ids[int(slot)] + codec.marker
            assert seq[end - len(option):end] == option  # the read position closes that option's own text
            if kind == "encoder":
                assert seq[int(pos)] == tok.mask_token_id
        # the passage itself is intact at the front
        assert batch["input_ids"][0].tolist()[len(codec.lead):len(codec.lead) + len(ids[0])] == ids[0]

    plain = codec.collate(ids, np.array([0]))["read_pos"]
    shuffled = codec.collate(ids, np.array([0]), np.array([0]), np.random.default_rng(1))["read_pos"]
    assert not torch.equal(plain, shuffled)


@pytest.mark.parametrize("kind", ["encoder", "decoder"])
def test_pairwise_layout(kind, tax, tiny_encoder, tiny_decoder):
    backbone = tiny_encoder if kind == "encoder" else tiny_decoder
    tok = load_tokenizer(backbone)
    spec = ReaderSpec(tax, {})
    codec = ReaderCodec(tok, spec, _mcfg(backbone, "pairwise", reader={"wrong_parent_rate": 1.0}))
    ids = codec.encode(["The quick brown fox. It was there!", "Some other words of it."])

    full = codec.collate(ids, np.array([0, 1]))
    assert full["input_ids"].shape[0] == 2 * spec.n_slots and full["asked"] is None
    assert full["read_slot"].tolist() == list(range(spec.n_slots)) * 2
    lengths = full["attention_mask"].sum(1)
    expected = torch.zeros_like(lengths) if kind == "encoder" else lengths - 1
    assert torch.equal(full["read_pos"], expected)

    y = np.array([int(tax.children(0)[0]), int(tax.children(3)[0])])  # a 5-model provider and a single-model one
    train = codec.collate(ids, np.array([0, 1]), y, np.random.default_rng(0))
    asked = train["asked"]
    assert asked.shape == (2, tax.n_providers)
    assert asked[0, 0] and asked[0].sum() == 2  # true provider + one wrong provider (rate 1.0)
    assert not asked[1, 3] and asked[1].sum() == 1  # single-model provider has no question of its own
    assert train["input_ids"].shape[0] < full["input_ids"].shape[0]


@pytest.mark.parametrize("kind,mode", [("encoder", "joint"), ("encoder", "pairwise"), ("decoder", "joint"),
                                       ("decoder", "pairwise")])
def test_reader_forward_and_backward(kind, mode, tax, tiny_encoder, tiny_decoder):
    torch.manual_seed(0)
    backbone = tiny_encoder if kind == "encoder" else tiny_decoder
    mcfg = _mcfg(backbone, mode)
    spec = ReaderSpec(tax, mcfg)
    codec = ReaderCodec(load_tokenizer(backbone), spec, mcfg)
    model = OptionReader(mcfg, tax, spec)
    ids = codec.encode(["The quick brown fox. It was there!", "Some other words of it.", "Then one more day."])
    y = np.array([0, 7, 17])

    model.train()
    out = model(codec.collate(ids, np.arange(3), y, np.random.default_rng(0)))
    assert out.provider_logits.shape == (3, tax.n_providers)
    assert out.cond_logits.shape == (3, tax.n_providers, tax.n_models)
    assert torch.allclose(out.leaf_logp.exp().sum(1), torch.ones(3), atol=1e-5)
    loss = hier_loss(out, torch.from_numpy(y), torch.from_numpy(tax.mask), smoothing=0.05)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.scorer[-1].weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters())

    # single-model providers: the model is certain given the provider, and "none" is not on offer
    model.eval()
    with torch.inference_mode():
        out = model(codec.collate(ids, np.arange(3)))
    for p in range(tax.n_providers):
        if len(tax.children(p)) == 1:
            assert torch.allclose(out.cond_logp[:, tax.children(p)[0]], torch.zeros(3), atol=1e-6)
            assert torch.isinf(out.none_logits[:, p]).all()


def test_sliced_inference_matches_one_pass(tax, tiny_encoder):
    torch.manual_seed(0)
    mcfg = _mcfg(tiny_encoder, "pairwise")
    spec = ReaderSpec(tax, mcfg)
    codec = ReaderCodec(load_tokenizer(tiny_encoder), spec, mcfg)
    model = OptionReader(mcfg, tax, spec).eval()
    batch = codec.collate(codec.encode(["The quick brown fox.", "Some other words of it."]), np.arange(2))
    with torch.inference_mode():
        model.max_rows = 10_000
        whole = model(batch).leaf_logp
        model.max_rows = 7
        sliced = model(batch).leaf_logp
    assert torch.allclose(whole, sliced, atol=1e-5)


def test_pairwise_scores_do_not_depend_on_other_options(tax, tiny_encoder):
    """Per-option reading: scoring one question alone gives the same scores as scoring all of them."""
    torch.manual_seed(0)
    mcfg = _mcfg(tiny_encoder, "pairwise")
    spec = ReaderSpec(tax, mcfg)
    codec = ReaderCodec(load_tokenizer(tiny_encoder), spec, mcfg)
    model = OptionReader(mcfg, tax, spec).eval()
    ids = codec.encode(["The quick brown fox. It was there!"])
    with torch.inference_mode():
        everything = model(codec.collate(ids, np.arange(1))).provider_logits
        seq, pos = zip(*(codec._pair(ids[0], s) for s in spec.questions[0].slots[::-1]))  # reversed order
        from ntl.models.reader import pad_ids

        input_ids, mask = pad_ids(list(seq), codec.tok.pad_token_id)
        vec = model._read(input_ids, mask, torch.arange(len(seq)), torch.tensor(pos))
        alone = model.scorer(model.norm(vec)).squeeze(-1).flip(0)
    assert torch.allclose(everything[0], alone, atol=1e-5)
