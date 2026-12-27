r"""Simplex blending.

.. math:: \min_w \frac1n\sum_i |y_i - w^\top \hat y_i|
   \quad \text{s.t.}\ w \ge 0,\ \mathbf 1^\top w = 1

MAE is non-smooth, so SLSQP minimizes the surrogate :math:`\sqrt{e^2+\delta^2}` from several starts,
and the candidate with the lowest *true* objective wins. The starts are candidates too, so the
result is never worse on the fitted rows than uniform weights or the best single model.

The ``mae_qwk`` objective adds :math:`1-\kappa`, where :math:`\kappa` is quadratic weighted kappa
on unrounded predictions, which is differentiable:

.. math::
   1-\kappa = \frac{\sum_i (y_i-p_i)^2 / n}
   {\mathrm{var}(y)+\mathrm{var}(p)+(\bar y-\bar p)^2}
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.optimize import minimize

Objective = Literal["mae", "mae_qwk"]

# With fewer rows than this, fitted weights or thresholds mostly describe noise.
MIN_FIT_ROWS = 10
_SMOOTHING = 0.02
_RANDOM_STARTS = 4


def _kappa_loss(blend: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """(1 - kappa, gradient with respect to the blend)."""
    expected = y.var() + blend.var() + (y.mean() - blend.mean()) ** 2
    if expected < 1e-12:  # both constant and equal
        return 0.0, np.zeros_like(blend)
    observed = np.mean((blend - y) ** 2)
    gradient = 2 * ((blend - y) - observed / expected * (blend - y.mean())) / len(y)
    return observed / expected, gradient / expected


def _check(predictions: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    predictions, y = np.asarray(predictions, dtype=float), np.asarray(y, dtype=float)
    if predictions.ndim != 2 or y.shape != (len(predictions),) or not predictions.size:
        raise ValueError("predictions must be (N, M) and y must be (N,)")
    if not (np.isfinite(predictions).all() and np.isfinite(y).all()):
        raise ValueError("predictions and y must be finite")
    return predictions, y


def fit_simplex_weights(
    predictions: np.ndarray, y: np.ndarray, seed: int = 42, objective: Objective = "mae"
) -> np.ndarray:
    """Weights (M,) for predictions (N, M): non-negative and summing to one."""
    predictions, y = _check(predictions, y)
    if objective not in ("mae", "mae_qwk"):
        raise ValueError(f"unknown objective: {objective!r}")
    n_models = predictions.shape[1]
    if n_models == 1:
        return np.ones(1)

    def true_loss(weights: np.ndarray) -> float:
        blend = predictions @ weights
        loss = float(np.abs(blend - y).mean())
        return loss + _kappa_loss(blend, y)[0] if objective == "mae_qwk" else loss

    def surrogate(weights: np.ndarray) -> tuple[float, np.ndarray]:
        blend = predictions @ weights
        smooth = np.sqrt((blend - y) ** 2 + _SMOOTHING**2)
        loss, gradient = smooth.mean(), (blend - y) / smooth / len(y)
        if objective == "mae_qwk":
            kappa, kappa_gradient = _kappa_loss(blend, y)
            loss, gradient = loss + kappa, gradient + kappa_gradient
        return float(loss), predictions.T @ gradient

    rng = np.random.default_rng(seed)
    starts = [
        np.full(n_models, 1 / n_models),
        *np.eye(n_models),
        *rng.dirichlet(np.ones(n_models), _RANDOM_STARTS),
    ]
    best, best_loss = starts[0], true_loss(starts[0])
    for start in starts:
        solution = minimize(
            surrogate,
            start,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={
                "type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)
            },
            options={"maxiter": 200, "ftol": 1e-9},
        ).x
        solution = np.clip(np.nan_to_num(solution, nan=0.0), 0.0, None)
        candidates = [start]
        if solution.sum() > 0:
            candidates.append(solution / solution.sum())
        for weights in candidates:
            loss = true_loss(weights)
            # The margin keeps the earlier candidate (uniform first) on numerical ties.
            if loss < best_loss - 1e-10:
                best, best_loss = weights, loss
    return best


def nested_blend(
    predictions: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    seed: int = 42,
    objective: Objective = "mae",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (nested OOF predictions (N,), weights (K, M) in the order of ``np.unique(folds)``).

    The weights that score fold f are fitted on rows outside f. With fewer than ``MIN_FIT_ROWS``
    such rows they are uniform.
    """
    predictions, y = _check(predictions, y)
    folds = np.asarray(folds)
    if folds.shape != y.shape:
        raise ValueError("folds must have one entry per row")
    blended = np.empty(len(y))
    weights = []
    for fold in np.unique(folds):
        held_out = folds == fold
        if (~held_out).sum() < MIN_FIT_ROWS:
            fitted = np.full(predictions.shape[1], 1 / predictions.shape[1])
        else:
            fitted = fit_simplex_weights(predictions[~held_out], y[~held_out], seed, objective)
        blended[held_out] = predictions[held_out] @ fitted
        weights.append(fitted)
    return blended, np.array(weights)
