"""The two-step output every head produces, and the loss trained on it.

    P(leaf) = P1(parent) * P2(leaf | parent)

`Steps` holds raw scores; probabilities are derived here so that the option reader, the fixed head
and the flat baseline are composed, trained and evaluated by exactly the same code.

"None of these". When decision 2 offers it, each parent's decision 2 is a softmax over that
parent's options plus "none". Under the true parent the target is the true option; under a wrong
parent the target is "none". Decision 2 then also says whether decision 1 looks right, which is
what lets the composed answer recover from a decision-1 mistake.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch
import torch.nn.functional as F


@dataclass
class Steps:
    step1_logits: torch.Tensor  # [B, P]
    step2_logits: torch.Tensor  # [B, P, L]; -inf where leaf l is not an option under parent a
    leaf_parent: torch.Tensor  # [L]
    none_logits: torch.Tensor | None = None  # [B, P]; -inf where "none" is not offered
    asked: torch.Tensor | None = None  # [B, P] False where decision 2 was not read for that parent

    @cached_property
    def step1_logp(self) -> torch.Tensor:
        return F.log_softmax(self.step1_logits.float(), dim=-1)

    @cached_property
    def _step2(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        scores = self.step2_logits.float()
        if self.none_logits is None:
            return F.log_softmax(scores, dim=-1), None
        logp = F.log_softmax(torch.cat([scores, self.none_logits.float().unsqueeze(-1)], dim=-1), dim=-1)
        return logp[..., :-1], logp[..., -1]

    @property
    def step2_logp(self) -> torch.Tensor:
        """[B, P, L] log P2(leaf | parent a), for every parent."""
        return self._step2[0]

    @property
    def none_logp(self) -> torch.Tensor | None:
        """[B, P] log P2(none of these | parent a)."""
        return self._step2[1]

    @property
    def cond_logp(self) -> torch.Tensor:
        """[B, L] log P2(leaf | its own parent)."""
        idx = self.leaf_parent.view(1, 1, -1).expand(self.step2_logits.shape[0], 1, -1)
        return self.step2_logp.gather(1, idx).squeeze(1)

    @property
    def joint_logp(self) -> torch.Tensor:
        """[B, L] log P1(parent) + log P2(leaf | parent). Sums to less than 1 when "none" holds mass."""
        return self.step1_logp[:, self.leaf_parent] + self.cond_logp

    @property
    def leaf_logp(self) -> torch.Tensor:
        """[B, L] the composed distribution, renormalised over the real leaves."""
        joint = self.joint_logp
        return joint - torch.logsumexp(joint, dim=-1, keepdim=True)


def two_step_loss(steps: Steps, y: torch.Tensor, none_weight: float = 0.5, step2_weight: float = 1.0,
                  smoothing: float = 0.0) -> tuple[torch.Tensor, dict[str, float]]:
    """CE(decision 1) + CE(decision 2 | true parent) + none_weight * CE(decision 2 | wrong parent -> none).

    Returns the loss and its three parts for logging.
    """
    y_parent = steps.leaf_parent[y]
    rows = torch.arange(y.shape[0], device=y.device)
    step1 = F.cross_entropy(steps.step1_logits.float(), y_parent, label_smoothing=smoothing)
    step2 = -steps.step2_logp[rows, y_parent, y].mean()
    loss = step1 + step2_weight * step2
    parts = {"step1": step1.item(), "step2": step2.item(), "none": 0.0}

    if steps.none_logits is not None and none_weight > 0:
        wrong = torch.isfinite(steps.none_logits)
        wrong[rows, y_parent] = False
        if steps.asked is not None:
            wrong &= steps.asked
        per_row = -(steps.none_logp.masked_fill(~wrong, 0.0)).sum(1) / wrong.sum(1).clamp(min=1)
        to_none = per_row.mean()
        loss = loss + none_weight * to_none
        parts["none"] = to_none.item()
    return loss, parts
