"""Codec layouts and the three heads on a random tiny encoder."""

import numpy as np
import pytest
import torch
from transformers import AutoModel, AutoTokenizer

from s1mini.codec import Codec, Layout
from s1mini.model import S1Model
from s1mini.runtime import read, read_logits
from s1mini.steps import two_step_loss

STATES = ["The refund was for one of them.", "It is out and they said so.", "Word."]


def _build(tiny_encoder, schema, head, mode="pairwise", **layout_kwargs):
    torch.manual_seed(0)
    reader = head == "reader"
    layout = Layout(schema, none_option=reader, **layout_kwargs)
    codec = Codec(AutoTokenizer.from_pretrained(tiny_encoder), layout, mode if reader else "plain", 32)
    model = S1Model(AutoModel.from_pretrained(tiny_encoder), schema, layout, head, scorer_hidden=16, max_rows=1000)
    return model, codec


def test_pairwise_layout(tiny_encoder, schema):
    _, codec = _build(tiny_encoder, schema, "reader", "pairwise")
    tok, layout = codec.tok, codec.layout
    ids = codec.encode(STATES)
    batch = codec.collate(ids, [0, 1])
    assert batch["input_ids"].shape[0] == 2 * layout.n_slots and batch["asked"].all()
    assert (batch["read_pos"] == 0).all() and (batch["input_ids"][:, 0] == tok.cls_token_id).all()
    first = batch["input_ids"][0].tolist()
    q, option = codec.q_ids[0], codec.opt_ids[0]
    assert first[1:1 + len(q)] == q and first[1 + len(q)] == tok.sep_token_id
    assert first[2 + len(q):2 + len(q) + len(option)] == option
    assert ids[0] == first[3 + len(q) + len(option):3 + len(q) + len(option) + len(ids[0])]

    some = codec.collate(ids, [0, 1], questions=[[0], [0, 2]])
    assert some["asked"].tolist() == [[False] * 4, [False, True, False, False]]
    assert some["input_ids"].shape[0] == 4 + 4 + 5  # decision 1 twice, plus technical's four options and "none"


def test_joint_layout(tiny_encoder, schema):
    _, codec = _build(tiny_encoder, schema, "reader", "joint")
    tok, layout = codec.tok, codec.layout
    ids = codec.encode(STATES)
    plain = codec.collate(ids, [0, 1])
    assert plain["input_ids"].shape[0] == 2 and plain["read_pos"].shape == (2 * layout.n_slots,)
    shuffled = codec.collate(ids, [0, 1], rng=np.random.default_rng(0))
    assert not torch.equal(plain["read_pos"], shuffled["read_pos"])
    for batch in (plain, shuffled):
        for row, pos, slot in zip(batch["read_row"], batch["read_pos"], batch["read_slot"]):
            seq = batch["input_ids"][row].tolist()
            option = codec.opt_ids[int(slot)]
            assert seq[int(pos)] == tok.mask_token_id and seq[int(pos) - len(option):int(pos)] == option
        assert batch["input_ids"][0].tolist()[1:1 + len(ids[0])] == ids[0]


def test_codec_requirements(tiny_encoder, schema):
    tok = AutoTokenizer.from_pretrained(tiny_encoder)
    with pytest.raises(ValueError, match="unknown input layout"):
        Codec(tok, Layout(schema), "pointer")
    tok.mask_token = None
    with pytest.raises(ValueError, match="MASK"):
        Codec(tok, Layout(schema), "joint")
    tok.cls_token = None
    with pytest.raises(ValueError, match="CLS"):
        Codec(tok, Layout(schema), "pairwise")


@pytest.mark.parametrize("head,mode", [("reader", "pairwise"), ("reader", "joint"), ("fixed", None), ("flat", None)])
def test_heads_forward_and_backward(head, mode, tiny_encoder, schema):
    model, codec = _build(tiny_encoder, schema, head, mode or "pairwise")
    ids = codec.encode(STATES)
    y = torch.tensor([0, 6, 9])
    model.train()
    steps = model(codec.collate(ids, [0, 1, 2]))
    assert steps.step1_logits.shape == (3, schema.n_parents)
    assert steps.step2_logits.shape == (3, schema.n_parents, schema.n_leaves)
    assert torch.allclose(steps.leaf_logp.exp().sum(1), torch.ones(3), atol=1e-5)
    assert (steps.none_logits is not None) == (head == "reader")
    loss, parts = two_step_loss(steps, y)
    assert torch.isfinite(loss) and set(parts) == {"step1", "step2", "none"}
    assert (parts["none"] > 0) == (head == "reader")
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())

    # an only child is certain given its parent, in every head
    assert torch.allclose(steps.step2_logp[:, 3, 9], torch.zeros(3), atol=1e-6)


def test_flat_head_is_a_plain_softmax(tiny_encoder, schema):
    model, codec = _build(tiny_encoder, schema, "flat")
    model.eval()
    batch = codec.collate(codec.encode(STATES), [0, 1, 2])
    with torch.inference_mode():
        steps = model(batch)
        plain = torch.log_softmax(model.leaf(model._pooled(batch)), dim=-1)
    assert torch.allclose(steps.joint_logp, plain, atol=1e-5)  # P1 * P2 is exactly the flat distribution
    assert torch.allclose(steps.leaf_logp, plain, atol=1e-5)


def test_pairwise_reads_are_independent_and_slicing_is_exact(tiny_encoder, schema):
    model, codec = _build(tiny_encoder, schema, "reader", "pairwise")
    ids = codec.encode(STATES)
    everything = read_logits(model, codec, ids)
    model.max_rows = 5
    assert all(np.allclose(everything[k], v, atol=1e-5) for k, v in read_logits(model, codec, ids, batch_size=2).items())

    # reading only some questions gives the same scores for those questions
    partial = read_logits(model, codec, ids, questions=[[0, 2], [0], []])
    assert np.allclose(partial["step1"][:2], everything["step1"][:2], atol=1e-5)
    assert np.allclose(partial["step2"][0, 1], everything["step2"][0, 1], atol=1e-5)
    assert np.allclose(partial["none"][0, 1], everything["none"][0, 1], atol=1e-5)
    assert (partial["step1"][2] == 0).all()  # nothing was read for the third state

    # the two-pass greedy and beam reads agree with the full read wherever they looked
    for chain, k in (("greedy", 1), ("beam", 2)):
        two_pass = read(model, codec, ids, chain, beam=2)
        assert np.allclose(two_pass["step1"], everything["step1"], atol=1e-5)
        top = np.argsort(-everything["step1"], axis=1)[:, :k]
        for n in range(len(ids)):
            for a in top[n]:
                assert np.allclose(two_pass["step2"][n, a], everything["step2"][n, a], atol=1e-5)


def test_training_loss_ignores_parents_that_were_not_read(tiny_encoder, schema):
    model, codec = _build(tiny_encoder, schema, "reader", "pairwise")
    ids = codec.encode(STATES)
    model.eval()
    y = torch.tensor([0, 6])  # true parents: billing, technical
    with torch.no_grad():
        full, _ = two_step_loss(model(codec.collate(ids, [0, 1])), y, none_weight=0.0)
        gold_only, parts = two_step_loss(model(codec.collate(ids, [0, 1], questions=[[0, 1], [0, 2]])), y)
    assert torch.allclose(full, gold_only, atol=1e-5) and parts["none"] == 0.0
