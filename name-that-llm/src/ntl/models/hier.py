"""The two-step decision shared by both neural pathways: provider first, then the model inside it.

    p(model | x) = p(provider | x) * p(model | provider, x)

`HierOutput` is the common currency. The fixed-head pathway fills it from a pooled feature vector
(`HierHead`, below); the option-reader pathway fills it by reading one score per written-out option
(`ntl.models.reader`). Loss, composition and reporting are therefore identical for both, so a
difference in scores is a difference between the two ways of producing option scores.

Step 2 is genuinely conditional: it is asked once per possible step-1 outcome and its softmax runs
only over that provider's models. Training teacher-forces step 2 on the true provider.

Optional "none of these" option at step 2. Without it, step 2 is forced to pick a model of
whatever provider step 1 chose, even when step 1 was wrong. With it, every wrong provider's step 2
is trained to answer "none", so step 2 also carries evidence about step 1, and the composed
distribution is renormalised over the real models.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import nn

from ntl.taxonomy import Taxonomy


@dataclass
class HierOutput:
    provider_logits: torch.Tensor  # [B, P]
    cond_logits: torch.Tensor  # [B, P, M]; -inf where model m is not a child of provider p
    leaf_provider: torch.Tensor  # [M]
    none_logits: torch.Tensor | None = None  # [B, P] step-2 "none of these"; -inf where not offered
    step2_asked: torch.Tensor | None = None  # [B, P] False where step 2 was not evaluated (None = all)

    @cached_property
    def provider_logp(self) -> torch.Tensor:
        return F.log_softmax(self.provider_logits.float(), dim=-1)

    @cached_property
    def _step2(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        cond = self.cond_logits.float()
        if self.none_logits is None:
            return F.log_softmax(cond, dim=-1), None
        logp = F.log_softmax(torch.cat([cond, self.none_logits.float().unsqueeze(-1)], dim=-1), dim=-1)
        return logp[..., :-1], logp[..., -1]

    @property
    def cond_logp_all(self) -> torch.Tensor:
        """[B, P, M] log p(model | provider=p), for every possible step-1 outcome."""
        return self._step2[0]

    @property
    def none_logp(self) -> torch.Tensor | None:
        """[B, P] log p(none of these | provider=p); None when the option is not used."""
        return self._step2[1]

    @property
    def cond_logp(self) -> torch.Tensor:
        """[B, M] log p(model | its own provider)."""
        idx = self.leaf_provider.view(1, 1, -1).expand(self.cond_logits.shape[0], 1, -1)
        return self.cond_logp_all.gather(1, idx).squeeze(1)

    @property
    def joint_logp(self) -> torch.Tensor:
        """[B, M] log of p(provider) * p(model | provider). Sums to less than 1 when "none" holds mass."""
        return self.provider_logp[:, self.leaf_provider] + self.cond_logp

    @property
    def leaf_logp(self) -> torch.Tensor:
        """[B, M] the composed distribution, renormalised over the real models."""
        joint = self.joint_logp
        return joint - torch.logsumexp(joint, dim=-1, keepdim=True)


def none_offered(tax: Taxonomy, none_option: bool, skip_single_child: bool) -> torch.Tensor:
    """[P] which providers get a "none of these" option at step 2.

    A provider with one model has nothing to choose at step 2. With `skip_single_child` its step 2
    is not asked at all (the model is certain given the provider); otherwise it becomes a
    two-way "that model or none" check.
    """
    n_children = torch.from_numpy(tax.mask).sum(1)
    if not none_option:
        return torch.zeros(tax.n_providers, dtype=torch.bool)
    return (n_children > 1) | (not skip_single_child)


class HierHead(nn.Module):
    """Fixed-head pathway: one linear layer per decision on top of a pooled feature vector."""

    def __init__(self, in_dim: int, tax: Taxonomy, hidden: int = 512, cond_dim: int = 64,
                 dropout: float = 0.1, none_option: bool = False, skip_single_child: bool = True):
        super().__init__()
        self.n_providers, self.n_models = tax.n_providers, tax.n_models
        self.none_option = bool(none_option)
        self.register_buffer("mask", torch.from_numpy(tax.mask), persistent=False)
        self.register_buffer("leaf_provider", torch.from_numpy(tax.leaf_provider), persistent=False)
        self.register_buffer("none_offered", none_offered(tax, none_option, skip_single_child), persistent=False)
        self.trunk = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.GELU(),
                                   nn.Dropout(dropout))
        self.provider = nn.Linear(hidden, self.n_providers)
        self.provider_emb = nn.Embedding(self.n_providers, cond_dim)
        # the last column is the "none of these" score when that option is on
        self.leaf = nn.Sequential(nn.Linear(hidden + cond_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, self.n_models + int(self.none_option)))

    def forward(self, features: torch.Tensor) -> HierOutput:
        h = self.trunk(features)
        provider_logits = self.provider(h)
        # run step 2 once per possible step-1 outcome: [B, P, hidden + cond]
        b = h.shape[0]
        cond_in = torch.cat([h.unsqueeze(1).expand(b, self.n_providers, -1),
                             self.provider_emb.weight.unsqueeze(0).expand(b, -1, -1)], dim=-1)
        scores = self.leaf(cond_in)
        cond_logits = scores[..., :self.n_models].masked_fill(~self.mask.unsqueeze(0), float("-inf"))
        none_logits = None
        if self.none_option:
            none_logits = scores[..., -1].masked_fill(~self.none_offered.unsqueeze(0), float("-inf"))
        return HierOutput(provider_logits, cond_logits, self.leaf_provider, none_logits)


def hier_loss(out: HierOutput, y: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None,
              smoothing: float = 0.0, step2_weight: float = 1.0, none_weight: float = 0.5) -> torch.Tensor:
    """Negative log-likelihood of the two-step decision.

        step 1 cross-entropy over providers
      + step 2 cross-entropy among the true provider's models (teacher forcing)
      + none_weight * cross-entropy towards "none of these" for the wrong providers' step 2
    The last term exists only when the output carries a "none" option.
    """
    y_provider = out.leaf_provider[y]
    step1 = F.cross_entropy(out.provider_logits.float(), y_provider, reduction="none", label_smoothing=smoothing)

    rows = torch.arange(y.shape[0], device=y.device)
    cond_true = out.cond_logp_all[rows, y_provider]  # [B, M], -inf outside the true provider
    step2 = -cond_true.gather(1, y.unsqueeze(1)).squeeze(1)
    if smoothing > 0:
        siblings = mask[y_provider]
        uniform = -(torch.where(siblings, cond_true, torch.zeros_like(cond_true)).sum(1) / siblings.sum(1))
        step2 = (1 - smoothing) * step2 + smoothing * uniform
    loss = step1 + step2_weight * step2

    if out.none_logits is not None and none_weight > 0:
        wrong = torch.isfinite(out.none_logits)
        wrong[rows, y_provider] = False
        if out.step2_asked is not None:
            wrong &= out.step2_asked
        to_none = -(out.none_logp.masked_fill(~wrong, 0.0)).sum(1) / wrong.sum(1).clamp(min=1)
        loss = loss + none_weight * to_none

    if weight is None:
        return loss.mean()
    return (loss * weight).sum() / weight.sum().clamp(min=1e-8)
