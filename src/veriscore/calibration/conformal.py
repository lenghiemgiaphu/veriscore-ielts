r"""CV+ conformal intervals with local scaling.

With fold model :math:`\hat f_{-k(i)}`, scale :math:`\hat s_{-k(i)}` and residual
:math:`R_i = |y_i - \hat f_{-k(i)}(x_i)| / \hat s_{-k(i)}(x_i)`:

.. math::
   L(x) = q^-_{\alpha}\{\hat f_{-k(i)}(x) - R_i\,\hat s_{-k(i)}(x)\},\quad
   U(x) = q^+_{\alpha}\{\hat f_{-k(i)}(x) + R_i\,\hat s_{-k(i)}(x)\}

where :math:`q^-` is the :math:`\lfloor\alpha(n+1)\rfloor`-th smallest value and :math:`q^+` the
:math:`\lceil(1-\alpha)(n+1)\rceil`-th. Intervals are clipped to [1, 9].

The CV+ worst-case guarantee is about :math:`1-2\alpha` (80% at alpha=0.1), not
:math:`1-\alpha`, and assumes exchangeability. It does not cover Track B prompt shift, and a
stack whose upstream parts saw row i weakens it further. Report empirical coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Zero disagreement between models does not mean zero uncertainty, and scores divide by the scale.
MIN_SCALE = 1e-3
_LOW, _HIGH = 1.0, 9.0
_CHUNK = 1024


@dataclass(frozen=True)
class Intervals:
    lower: np.ndarray
    upper: np.ndarray


def _bounded(lower: np.ndarray, upper: np.ndarray) -> Intervals:
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
    return Intervals(np.clip(lower, _LOW, _HIGH), np.clip(upper, _LOW, _HIGH))


def _upper_rank(n: int, alpha: float) -> int:
    # The tolerance undoes float noise such as 0.9 * 30 = 27.000000000000004.
    return math.ceil((1 - alpha) * (n + 1) - 1e-9)


def _lower_rank(n: int, alpha: float) -> int:
    return math.floor(alpha * (n + 1) + 1e-9)


def _scales(scales: np.ndarray, shape: tuple[int, ...], locally_adaptive: bool) -> np.ndarray:
    if not locally_adaptive:
        return np.ones(shape)
    scales = np.asarray(scales, dtype=float)
    if scales.shape != shape or not np.isfinite(scales).all():
        raise ValueError(f"scales must be finite with shape {shape}")
    return np.maximum(scales, MIN_SCALE)


def _check_rows(
    oof_predictions: np.ndarray, y: np.ndarray, folds: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    predictions, y = np.asarray(oof_predictions, dtype=float), np.asarray(y, dtype=float)
    folds = np.asarray(folds)
    if predictions.ndim != 1 or not predictions.shape == y.shape == folds.shape:
        raise ValueError("predictions, y and folds must be vectors of equal length")
    if not len(y) or not (np.isfinite(predictions).all() and np.isfinite(y).all()):
        raise ValueError("predictions and y must be finite and non-empty")
    return predictions, y, folds


class CVPlusConformal:
    """Intervals for new essays from the fold models. See the module docstring."""

    def __init__(self, alpha: float = 0.10, locally_adaptive: bool = True) -> None:
        self.alpha = alpha
        self.locally_adaptive = locally_adaptive

    def fit(
        self, oof_predictions: np.ndarray, y: np.ndarray, folds: np.ndarray, oof_scales: np.ndarray
    ) -> CVPlusConformal:
        predictions, y, folds = _check_rows(oof_predictions, y, folds, self.alpha)
        scales = _scales(oof_scales, y.shape, self.locally_adaptive)
        self.folds_, self.columns_ = np.unique(folds, return_inverse=True)
        self.scores_ = np.abs(y - predictions) / scales
        return self

    def predict(self, fold_predictions: np.ndarray, fold_scales: np.ndarray) -> Intervals:
        """Inputs have shape (n_test, n_folds); column k is the model of ``folds_[k]``.

        A bound whose order statistic does not exist, because there are too few calibration rows,
        is the end of the band scale.
        """
        if not hasattr(self, "scores_"):
            raise RuntimeError("CVPlusConformal is not fitted")
        centers = np.asarray(fold_predictions, dtype=float)
        if centers.ndim != 2 or centers.shape[1] != len(self.folds_):
            raise ValueError(f"expected one column for each of {len(self.folds_)} folds")
        if not np.isfinite(centers).all():
            raise ValueError("fold predictions must be finite")
        scales = _scales(fold_scales, centers.shape, self.locally_adaptive)
        n = len(self.scores_)
        low_rank, high_rank = _lower_rank(n, self.alpha), _upper_rank(n, self.alpha)
        lower, upper = np.full(len(centers), _LOW), np.full(len(centers), _HIGH)
        for start in range(0, len(centers), _CHUNK):
            rows = slice(start, start + _CHUNK)
            middle = centers[rows][:, self.columns_]
            margin = scales[rows][:, self.columns_] * self.scores_
            if low_rank >= 1:
                lower[rows] = np.partition(middle - margin, low_rank - 1, axis=1)[:, low_rank - 1]
            if high_rank <= n:
                upper[rows] = np.partition(middle + margin, high_rank - 1, axis=1)[:, high_rank - 1]
        return _bounded(lower, upper)


def cross_conformal_intervals(
    oof_predictions: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    scales: np.ndarray,
    alpha: float = 0.10,
    locally_adaptive: bool = True,
) -> Intervals:
    r"""Intervals for the out-of-fold rows themselves, to measure coverage without a test set.

    A row in fold f gets :math:`\hat f(x) \pm \hat q\,\hat s(x)`, where :math:`\hat q` is the
    :math:`\lceil(1-\alpha)(n+1)\rceil`-th smallest score among the n rows outside f. Its own label,
    and every label in its fold, are therefore never used. If that rank exceeds n the interval is
    the whole scale.

    This is an evaluation device, not the interval served for new essays (:class:`CVPlusConformal`).
    It has no finite-sample guarantee: the scores outside f come from models that were trained on
    fold f, so they are not exchangeable with the scores inside it. Coverage near
    :math:`1-\alpha` is expected when the fold models are stable and rows are exchangeable. Prompt
    shift (Track B) breaks the second condition.
    """
    predictions, y, folds = _check_rows(oof_predictions, y, folds, alpha)
    used = _scales(scales, y.shape, locally_adaptive)
    scores = np.abs(y - predictions) / used
    margin = np.full(len(y), np.inf)
    for fold in np.unique(folds):
        held_out = folds == fold
        others = np.sort(scores[~held_out])
        rank = _upper_rank(len(others), alpha)
        if rank <= len(others):
            margin[held_out] = others[rank - 1] * used[held_out]
    return _bounded(predictions - margin, predictions + margin)
