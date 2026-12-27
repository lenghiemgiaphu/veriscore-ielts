r"""Simplex blending.

.. math:: \min_w \frac1n\sum_i |y_i - w^\top \hat y_i|
   \quad \text{s.t.}\ w \ge 0,\ \mathbf 1^\top w = 1

MAE is non-smooth for SLSQP: use several starts (or a smooth Huber surrogate).
"""

from __future__ import annotations

import numpy as np


def fit_simplex_weights(predictions: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    raise NotImplementedError("TODO(Phase 4): SLSQP; keep the best of uniform and random starts")


def nested_blend(
    predictions: np.ndarray, y: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (nested OOF predictions, per-fold weights)."""
    raise NotImplementedError("TODO(Phase 4): weights for fold f come from rows outside f")
