r"""Ordinal multi-task losses.

Bands :math:`y \in \{1.0, 1.5, \dots, 9.0\}`, thresholds :math:`\tau_k = 1 + 0.5k`,
:math:`k = 0..15`, :math:`p_k \approx P(y > \tau_k)`, and

.. math:: \hat y = 1 + 0.5\sum_{k=0}^{15} p_k

Heads differ in how logits :math:`z` give :math:`p`:

- ``cumulative`` and ``coral``: :math:`p_k = \sigma(z_k)`. CORAL shares one slope across thresholds
  inside the model, so the loss is the same.
- ``corn``: :math:`p_k = \prod_{j \le k}\sigma(z_j)`, non-increasing by construction.

Targets are ordered (overall, tr, cc, lr, gra); NaN targets are masked. Everything is computed in
float32 (float64 input stays float64), also under fp16 autocast.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

NUM_THRESHOLDS = 16
TARGETS: tuple[str, ...] = ("overall", "tr", "cc", "lr", "gra")
HEADS: tuple[str, ...] = ("cumulative", "coral", "corn")


def _full(x: Tensor) -> Tensor:
    return x if x.dtype == torch.float64 else x.float()


def _check_head(head: str) -> None:
    if head not in HEADS:
        raise ValueError(f"unknown head: {head!r}")


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean over rows per target, (B, T) to (T,). A target without observed rows gives 0."""
    return (values * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1)


def bands_to_cumulative(bands: Tensor) -> tuple[Tensor, Tensor]:
    r""":math:`t_k = \mathbb{1}[y > \tau_k]`. Returns (targets (B,T,16), mask (B,T)).

    Missing bands have a False mask and all-zero targets.
    """
    thresholds = 1.0 + 0.5 * torch.arange(NUM_THRESHOLDS, device=bands.device, dtype=torch.float32)
    # NaN compares False, so missing bands are zero-filled.
    return (bands.unsqueeze(-1) > thresholds).float(), ~torch.isnan(bands)


def cumulative_probabilities(logits: Tensor, head: str = "cumulative") -> Tensor:
    r""":math:`P(y > \tau_k)` for every threshold, same shape as ``logits``."""
    _check_head(head)
    logits = _full(logits)
    if head == "corn":
        return F.logsigmoid(logits).cumsum(dim=-1).exp()
    return logits.sigmoid()


def expected_band(logits: Tensor, head: str = "cumulative") -> Tensor:
    """Expected band in [1, 9], shape (..., 16) to (...)."""
    return 1.0 + 0.5 * cumulative_probabilities(logits, head).sum(dim=-1)


def cumulative_bce(logits: Tensor, bands: Tensor) -> Tensor:
    r""":math:`-\frac{1}{16}\sum_k [t_k\log p_k + (1-t_k)\log(1-p_k)]`, averaged over observed rows.

    Returns one value per target, shape (T,).
    """
    logits = _full(logits)
    targets, mask = bands_to_cumulative(bands)
    losses = F.binary_cross_entropy_with_logits(logits, targets.to(logits), reduction="none")
    return _masked_mean(losses.mean(dim=-1), mask)


def corn_loss(logits: Tensor, bands: Tensor) -> Tensor:
    r"""Conditional BCE for threshold :math:`k` over samples with :math:`y > \tau_{k-1}`.

    Threshold 0 uses every observed row. The sum is divided by the number of (row, threshold)
    pairs in the conditional sets. Returns one value per target, shape (T,).
    """
    logits = _full(logits)
    targets, mask = bands_to_cumulative(bands)
    conditional = torch.cat([torch.ones_like(targets[..., :1]), targets[..., :-1]], dim=-1)
    conditional = (conditional * mask.unsqueeze(-1)).to(logits)
    losses = F.binary_cross_entropy_with_logits(logits, targets.to(logits), reduction="none")
    return (losses * conditional).sum(dim=(0, 2)) / conditional.sum(dim=(0, 2)).clamp(min=1)


def _inversions(logits: Tensor, head: str) -> Tensor:
    """Monotonicity term per row and target, (..., 16) to (...)."""
    if head == "corn":  # zero by construction; skip float noise in the cumulative product
        return _full(logits).sum(dim=-1) * 0.0
    p = cumulative_probabilities(logits, head)
    return (p[..., 1:] - p[..., :-1]).clamp(min=0).square().mean(dim=-1)


def monotonicity_penalty(logits: Tensor, head: str = "cumulative") -> Tensor:
    r""":math:`\mathcal L = \frac{1}{K-1}\sum_{k=0}^{K-2}\max(0, p_{k+1}-p_k)^2`, K = 16,
    averaged over batch and targets."""
    _check_head(head)
    return _inversions(logits, head).mean()


def rubric_coupling_loss(logits: Tensor, mask: Tensor, head: str = "cumulative") -> Tensor:
    r""":math:`\mathrm{SmoothL1}(\hat y_{ov}, \frac14\sum_{r}\hat y_r)`,
    only for rows with all four sub-scores. The unrounded mean is used, so it is a soft prior.

    ``mask`` has shape (B, 5). Returns a differentiable zero if no row qualifies.
    """
    bands = expected_band(logits, head)
    rows = mask[:, 1:].all(dim=1)
    losses = F.smooth_l1_loss(bands[:, 0], bands[:, 1:].mean(dim=1), reduction="none")
    return (losses * rows).sum() / rows.sum().clamp(min=1)


class MultiTaskOrdinalLoss(nn.Module):
    r"""Weighted total of the ordinal, Huber, monotonicity and coupling terms.

    .. math::
       \mathcal L = \frac{1}{\sum_t w_t}\sum_t w_t\left(\mathcal L_{ord}(t)
       + \alpha\,\mathcal L_{Huber}(t) + \beta\,\mathcal L_{mono}(t)\right)
       + \gamma\,\mathcal L_{couple}

    The overall band has :math:`w = 1` and each sub-score has ``sub_score_weight``. The divisor is
    the constant sum of the configured weights, not of the targets seen in a batch, so batches
    without sub-scores do not give the overall band extra weight. A target with zero weight is
    left out of the graph. All per-target terms, including monotonicity, use observed rows only.

    Optional Kendall weighting replaces :math:`w_t` in the ordinal term by
    :math:`\sum_t (e^{-s_t}\mathcal L_{ord}(t) + \tfrac12 s_t)`, :math:`s_t = \log\sigma_t^2`,
    over targets observed in the batch, divided by the number of weighted targets. The learned
    ``log_variances`` must be given to the optimizer.

    The returned components satisfy
    ``total = ordinal + alpha * huber + beta * monotonicity + gamma * coupling``.
    """

    def __init__(
        self,
        monotonicity_weight: float = 0.1,
        coupling_weight: float = 0.2,
        uncertainty_weighting: bool = False,
        head: str = "cumulative",
        sub_score_weight: float = 0.5,
        huber_weight: float = 0.1,
    ) -> None:
        super().__init__()
        _check_head(head)
        if min(monotonicity_weight, coupling_weight, sub_score_weight, huber_weight) < 0:
            raise ValueError("loss weights must not be negative")
        self.monotonicity_weight = monotonicity_weight
        self.coupling_weight = coupling_weight
        self.huber_weight = huber_weight
        self.head = head
        self.active = len(TARGETS) if sub_score_weight > 0 else 1
        weights = torch.tensor([1.0] + [sub_score_weight] * (len(TARGETS) - 1))[: self.active]
        self.register_buffer("weights", weights / weights.sum(), persistent=False)
        self.log_variances = (
            nn.Parameter(torch.zeros(self.active)) if uncertainty_weighting else None
        )

    def forward(self, logits: Tensor, bands: Tensor) -> dict[str, Tensor]:
        """``logits`` (B, 5, 16) and ``bands`` (B, 5) with NaN for missing values."""
        with torch.amp.autocast(logits.device.type, enabled=False):
            logits = _full(logits)
            mask = ~torch.isnan(bands)
            columns = slice(self.active)
            used, truth, seen = logits[:, columns], bands[:, columns], mask[:, columns]
            weights = self.weights.to(logits)

            per_target = (corn_loss if self.head == "corn" else cumulative_bce)(used, truth)
            if self.log_variances is None:
                ordinal = (weights * per_target).sum()
            else:
                s = self.log_variances.to(logits)
                ordinal = ((s.neg().exp() * per_target + 0.5 * s) * seen.any(dim=0)).sum()
                ordinal = ordinal / self.active

            # Fill missing bands before the loss: NaN * 0 would still give NaN gradients.
            filled = torch.where(seen, truth, torch.ones_like(truth)).to(logits)
            errors = F.huber_loss(expected_band(used, self.head), filled, reduction="none")
            huber = (weights * _masked_mean(errors, seen)).sum()
            monotonicity = (weights * _masked_mean(_inversions(used, self.head), seen)).sum()
            total = (
                ordinal + self.huber_weight * huber + self.monotonicity_weight * monotonicity
            )
            coupling = logits.new_zeros(())
            if self.coupling_weight > 0:
                coupling = rubric_coupling_loss(logits, mask, self.head)
                total = total + self.coupling_weight * coupling
        return {
            "total": total,
            "ordinal": ordinal,
            "huber": huber,
            "monotonicity": monotonicity,
            "coupling": coupling,
        }
