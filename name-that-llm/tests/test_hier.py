"""The shared two-step output and loss."""

import numpy as np
import torch

from ntl.models.hier import HierHead, HierOutput, hier_loss, none_offered


def _labels(tax, n=12, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).integers(0, tax.n_models, size=n))


def test_fixed_head_is_a_proper_distribution(tax):
    torch.manual_seed(0)
    head = HierHead(16, tax, hidden=24, cond_dim=8).eval()
    out = head(torch.randn(5, 16))
    assert out.provider_logits.shape == (5, tax.n_providers)
    assert out.cond_logits.shape == (5, tax.n_providers, tax.n_models)
    assert out.none_logits is None
    # without a "none" option the product of the two steps already sums to one
    assert torch.allclose(out.joint_logp.exp().sum(1), torch.ones(5), atol=1e-5)
    # step 2 only ever puts mass on the children of the provider it is conditioned on
    cond = out.cond_logp_all.exp()
    assert torch.allclose(cond.sum(-1), torch.ones(5, tax.n_providers), atol=1e-5)
    assert float(cond.detach()[:, ~torch.from_numpy(tax.mask)].abs().max()) == 0.0


def test_none_option_only_where_there_is_a_choice(tax):
    offered = none_offered(tax, True, True)
    n_children = tax.mask.sum(1)
    assert offered.tolist() == (n_children > 1).tolist()
    assert none_offered(tax, True, False).all()
    assert not none_offered(tax, False, False).any()


def test_none_option_renormalises_over_real_models(tax):
    torch.manual_seed(0)
    head = HierHead(16, tax, hidden=24, cond_dim=8, none_option=True).eval()
    out = head(torch.randn(4, 16))
    assert out.none_logits.shape == (4, tax.n_providers)
    assert (out.joint_logp.exp().sum(1) < 1).all()  # some mass sits on "none"
    assert torch.allclose(out.leaf_logp.exp().sum(1), torch.ones(4), atol=1e-5)
    single = torch.from_numpy(tax.mask.sum(1) == 1)
    assert torch.isinf(out.none_logits[:, single]).all()  # single-model providers are not asked
    step2_total = out.cond_logp_all.exp().sum(-1) + out.none_logp.exp()
    assert torch.allclose(step2_total, torch.ones_like(step2_total), atol=1e-5)


def test_loss_is_finite_and_trains_every_part(tax):
    torch.manual_seed(0)
    for none_option in (False, True):
        head = HierHead(16, tax, hidden=24, cond_dim=8, none_option=none_option)
        y = _labels(tax)
        loss = hier_loss(head(torch.randn(len(y), 16)), y, head.mask, torch.ones(len(y)), smoothing=0.05)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_none_term_pushes_wrong_providers_to_none(tax):
    """Raising the "none" score of wrong providers must lower the loss; of the true provider, raise it."""
    b, p, m = 6, tax.n_providers, tax.n_models
    y = _labels(tax, b, seed=3)
    lp = torch.from_numpy(tax.leaf_provider)
    mask = torch.from_numpy(tax.mask)
    cond = torch.zeros(b, p, m).masked_fill(~mask.unsqueeze(0), float("-inf"))

    def loss_with(none):
        return float(hier_loss(HierOutput(torch.zeros(b, p), cond, lp, none), y, mask))

    base = loss_with(torch.zeros(b, p))
    is_true = torch.zeros(b, p, dtype=torch.bool)
    is_true[torch.arange(b), lp[y]] = True
    assert loss_with(torch.where(is_true, 0.0, 3.0)) < base
    assert loss_with(torch.where(is_true, 3.0, 0.0)) > base


def test_step2_asked_limits_the_none_term(tax):
    b, p, m = 4, tax.n_providers, tax.n_models
    y = _labels(tax, b, seed=5)
    lp = torch.from_numpy(tax.leaf_provider)
    mask = torch.from_numpy(tax.mask)
    cond = torch.zeros(b, p, m).masked_fill(~mask.unsqueeze(0), float("-inf"))
    none = torch.randn(b, p)
    nothing_asked = HierOutput(torch.zeros(b, p), cond, lp, none, torch.zeros(b, p, dtype=torch.bool))
    no_none_term = hier_loss(HierOutput(torch.zeros(b, p), cond, lp, none), y, mask, none_weight=0.0)
    assert torch.allclose(hier_loss(nothing_asked, y, mask), no_none_term)
