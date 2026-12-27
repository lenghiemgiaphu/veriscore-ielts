r"""Paired comparison against baseline_v1 on identical rows and folds.

:math:`d_i = |y_i-\hat y^{v2}_i| - |y_i-\hat y^{base}_i|`; negative favours v2.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    n_samples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return (mean difference, lower, upper)."""
    raise NotImplementedError("TODO(Phase 4): resample rows, or whole prompt groups on Track B")


def wilcoxon_test(errors_a: np.ndarray, errors_b: np.ndarray) -> float:
    raise NotImplementedError("TODO(Phase 4): two-sided p-value; 1.0 if all differences are zero")
