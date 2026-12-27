r"""Band rounding: half-up :math:`\lfloor 2x + 0.5\rfloor/2` clipped to [1, 9], or
learned thresholds (OptRounder)."""

from __future__ import annotations

import numpy as np


def round_half_up_band(values: np.ndarray) -> np.ndarray:
    """Half-up to the nearest 0.5. Not ``np.round``, which sends 6.25 to 6.0 (ties-to-even)."""
    return np.floor(2.0 * np.clip(values, 1.0, 9.0) + 0.5) / 2.0


class OptRounder:
    def fit(self, predictions: np.ndarray, y: np.ndarray) -> OptRounder:
        raise NotImplementedError("TODO(Phase 4): 16 ordered thresholds minimizing MAE")

    def predict(self, predictions: np.ndarray) -> np.ndarray:
        raise NotImplementedError("TODO(Phase 4): map through fitted thresholds")


def nested_round(predictions: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    raise NotImplementedError("TODO(Phase 4): fit thresholds outside each scored fold")
