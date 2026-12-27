r"""Band rounding: half-up :math:`\lfloor 2x + 0.5\rfloor/2` clipped to [1, 9], or
learned thresholds (OptRounder)."""

from __future__ import annotations

import numpy as np

from veriscore.calibration.ensemble import MIN_FIT_ROWS

# Threshold j separates band 1 + 0.5j from band 1.5 + 0.5j.
HALF_UP_THRESHOLDS = 1.25 + 0.5 * np.arange(16)


def round_half_up_band(values: np.ndarray) -> np.ndarray:
    """Half-up to the nearest 0.5. Not ``np.round``, which sends 6.25 to 6.0 (ties-to-even)."""
    return np.floor(2.0 * np.clip(values, 1.0, 9.0) + 0.5) / 2.0


class OptRounder:
    """Sixteen ordered thresholds that minimize MAE, found by coordinate descent.

    MAE is piecewise constant in the thresholds, so gradient-free optimizers such as Nelder-Mead
    stall on it. Instead each threshold is moved in turn to its exact optimum between its two
    neighbours. Descent starts from the half-up thresholds and accepts strict improvements only,
    so the result is never worse than half-up on the fitted rows, and thresholds next to bands
    that never occur stay where they are.
    """

    def __init__(self, max_rounds: int = 100) -> None:
        self.max_rounds = max_rounds

    def fit(self, predictions: np.ndarray, y: np.ndarray) -> OptRounder:
        x, y = np.asarray(predictions, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape or not len(x):
            raise ValueError("predictions and y must be non-empty vectors of equal length")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("predictions and y must be finite")
        order = np.argsort(x, kind="stable")
        x, y = np.clip(x[order], 1.0, 9.0), y[order]
        thresholds = HALF_UP_THRESHOLDS.copy()
        for _ in range(self.max_rounds):
            moved = [self._improve(j, thresholds, x, y) for j in range(len(thresholds))]
            if not any(moved):
                break
        self.thresholds_ = thresholds
        return self

    @staticmethod
    def _improve(j: int, thresholds: np.ndarray, x: np.ndarray, y: np.ndarray) -> bool:
        """Move threshold ``j`` in place if that lowers the absolute error."""
        low = thresholds[j - 1] if j > 0 else 0.5
        high = thresholds[j + 1] if j + 1 < len(thresholds) else 9.5
        # Only rows between the neighbouring thresholds change band when this one moves.
        start, stop = np.searchsorted(x, [low, high], side="left")
        values, truth = x[start:stop], y[start:stop]
        if not len(values):
            return False
        below = np.abs(truth - (1.0 + 0.5 * j))
        above = np.abs(truth - (1.5 + 0.5 * j))
        # cost[i]: the first i rows get the lower band.
        cost = np.concatenate([[0.0], np.cumsum(below - above)])
        allowed = np.concatenate([[True], values[1:] > values[:-1], [True]])
        current = cost[np.searchsorted(values, thresholds[j], side="left")]
        lowest = cost[allowed].min()
        if lowest >= current - 1e-9:
            return False
        edges = np.concatenate([[low], values, [high]])
        options = []
        for i in np.flatnonzero(allowed & (cost <= lowest + 1e-9)):
            left, right = edges[i], edges[i + 1]
            middle = (left + right) / 2
            default = HALF_UP_THRESHOLDS[j]
            if left < default <= right:
                middle = default
            elif not left < middle <= right:  # neighbouring floats
                middle = right
            options.append(middle)
        thresholds[j] = min(options, key=lambda t: abs(t - HALF_UP_THRESHOLDS[j]))
        return True

    def predict(self, predictions: np.ndarray) -> np.ndarray:
        """A value equal to a threshold gets the higher band, as in half-up rounding."""
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("OptRounder is not fitted")
        x = np.asarray(predictions, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("predictions must be finite")
        return 1.0 + 0.5 * np.searchsorted(self.thresholds_, np.clip(x, 1.0, 9.0), side="right")


def nested_round(predictions: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Round each fold with thresholds fitted on the other folds.

    With fewer than ``MIN_FIT_ROWS`` rows outside a fold, that fold uses half-up rounding.
    """
    predictions, y, folds = np.asarray(predictions, dtype=float), np.asarray(y), np.asarray(folds)
    if not predictions.shape == y.shape == folds.shape:
        raise ValueError("predictions, y and folds must have the same length")
    rounded = np.empty(len(predictions))
    for fold in np.unique(folds):
        held_out = folds == fold
        if (~held_out).sum() < MIN_FIT_ROWS:
            rounded[held_out] = round_half_up_band(predictions[held_out])
        else:
            rounder = OptRounder().fit(predictions[~held_out], y[~held_out])
            rounded[held_out] = rounder.predict(predictions[held_out])
    return rounded
