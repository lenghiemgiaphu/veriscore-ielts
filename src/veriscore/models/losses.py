r"""Ordinal multi-task losses.

Bands :math:`y \in \{1.0, 1.5, \dots, 9.0\}`, thresholds :math:`\tau_k = 1 + 0.5k`,
:math:`k = 0..15`, :math:`p_k = \sigma(z_k) \approx P(y > \tau_k)`, and

.. math:: \hat y = 1 + 0.5\sum_{k=0}^{15} p_k

Targets are ordered (overall, tr, cc, lr, gra); NaN targets are masked.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

NUM_THRESHOLDS = 16
TARGETS: tuple[str, ...] = ("overall", "tr", "cc", "lr", "gra")


def bands_to_cumulative(bands: Tensor) -> tuple[Tensor, Tensor]:
    r""":math:`t_k = \mathbb{1}[y > \tau_k]`. Returns (targets (B,T,16), mask (B,T))."""
    raise NotImplementedError("TODO(Phase 3): NaN rows masked, targets zero-filled")


def expected_band(logits: Tensor, head: str = "cumulative") -> Tensor:
    r"""Cumulative: formula above. CORN: :math:`p_k = \prod_{j \le k}\sigma(z_j)`."""
    raise NotImplementedError("TODO(Phase 3): (..., 16) logits to (...) bands")


def cumulative_bce(logits: Tensor, bands: Tensor) -> Tensor:
    r""":math:`-\frac{1}{16}\sum_k [t_k\log p_k + (1-t_k)\log(1-p_k)]` per observed target."""
    raise NotImplementedError("TODO(Phase 3): BCE-with-logits, per-target mean over the mask")


def corn_loss(logits: Tensor, bands: Tensor) -> Tensor:
    r"""Conditional BCE for threshold :math:`k` over samples with :math:`y > \tau_{k-1}`."""
    raise NotImplementedError("TODO(Phase 3): CORN conditional training sets")


def monotonicity_penalty(logits: Tensor) -> Tensor:
    r""":math:`\mathcal L = \frac{1}{K-1}\sum_{k=0}^{K-2}\max(0, p_{k+1}-p_k)^2`, K = 16."""
    raise NotImplementedError("TODO(Phase 3): average over batch and targets")


def rubric_coupling_loss(logits: Tensor, mask: Tensor) -> Tensor:
    r""":math:`\mathrm{SmoothL1}(\hat y_{ov}, \frac14\sum_{r}\hat y_r)`,
    only for rows with all four sub-scores. The unrounded mean is used, so it is a soft prior.
    """
    raise NotImplementedError("TODO(Phase 3): return a differentiable zero if no row qualifies")


class MultiTaskOrdinalLoss(nn.Module):
    r"""Weighted total. Optional Kendall weighting:
    :math:`\sum_t e^{-s_t}\mathcal L_t + \tfrac12 s_t`, :math:`s_t = \log\sigma_t^2`,
    applied to BCE-type terms for observed tasks only.
    """

    def __init__(
        self,
        monotonicity_weight: float = 0.1,
        coupling_weight: float = 0.2,
        uncertainty_weighting: bool = False,
        head: str = "cumulative",
    ) -> None:
        super().__init__()
        raise NotImplementedError("TODO(Phase 3): store weights; create log-variance params")

    def forward(self, logits: Tensor, bands: Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError("TODO(Phase 3): return total and each component")
