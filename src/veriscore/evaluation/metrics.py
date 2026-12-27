r"""Scoring metrics. QWK uses band indices :math:`2(y-1)` over all 17 classes:
:math:`\kappa = 1 - \sum w_{ij}O_{ij} / \sum w_{ij}E_{ij}`, :math:`w_{ij}=(i-j)^2/16^2`.

ECE is defined on the ordinal threshold probabilities:
:math:`\sum_b \frac{n_b}{n}|\mathrm{freq}_b - \mathrm{conf}_b|`.
"""

from __future__ import annotations

import numpy as np


def regression_metrics(y: np.ndarray, raw: np.ndarray, rounded: np.ndarray) -> dict[str, float]:
    raise NotImplementedError(
        "TODO(Phase 4): mae_raw, mae_rounded, rmse, qwk, pearson, spearman, exact_acc, "
        "within_half_acc; NaN-safe for constant inputs"
    )


def threshold_ece(probabilities: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    raise NotImplementedError("TODO(Phase 4): pool (sample, threshold) pairs")


def interval_metrics(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, float]:
    raise NotImplementedError("TODO(Phase 4): empirical coverage and mean width")
