r"""Paired comparison against baseline_v1 on identical rows and folds.

:math:`d_i = |y_i-\hat y^{v2}_i| - |y_i-\hat y^{base}_i|`; negative favours v2.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

_CHUNK_CELLS = 5_000_000


def _differences(errors_a: np.ndarray, errors_b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(errors_a, dtype=float), np.asarray(errors_b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError("paired errors must be non-empty vectors of the same length")
    difference = a - b
    if not np.isfinite(difference).all():
        raise ValueError("paired errors must be finite")
    return difference


def paired_bootstrap_ci(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    n_samples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return (mean of a - b, lower, upper) with a percentile interval.

    With ``groups`` whole clusters are resampled, because errors on the same prompt are not
    independent. The mean stays a mean over rows, so large clusters count more.
    """
    difference = _differences(errors_a, errors_b)
    if n_samples < 1 or not 0 < alpha < 1:
        raise ValueError("n_samples must be positive and alpha in (0, 1)")
    if groups is None:
        sums, sizes = difference, np.ones(len(difference))
    else:
        if len(groups) != len(difference):
            raise ValueError("groups must have one entry per row")
        _, cluster = np.unique(np.asarray(groups), return_inverse=True)
        sums, sizes = np.bincount(cluster, weights=difference), np.bincount(cluster)
    rng = np.random.default_rng(seed)
    n = len(sums)
    chunk = max(1, _CHUNK_CELLS // n)
    means = []
    for start in range(0, n_samples, chunk):
        drawn = rng.integers(0, n, size=(min(chunk, n_samples - start), n))
        means.append(sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1))
    lower, upper = np.quantile(np.concatenate(means), [alpha / 2, 1 - alpha / 2])
    return float(difference.mean()), float(lower), float(upper)


def wilcoxon_test(errors_a: np.ndarray, errors_b: np.ndarray) -> float:
    """Two-sided signed-rank p-value; 1.0 if all differences are zero.

    Differences are rounded to 1e-12 first, so float noise does not break ties. Rows count as
    independent: with several essays per prompt, prefer the cluster bootstrap.
    """
    difference = np.round(_differences(errors_a, errors_b), 12)
    if not difference.any():
        return 1.0
    return float(wilcoxon(difference, alternative="two-sided").pvalue)
