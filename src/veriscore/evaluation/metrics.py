r"""Scoring metrics. QWK uses band indices :math:`2(y-1)` over all 17 classes:
:math:`\kappa = 1 - \sum w_{ij}O_{ij} / \sum w_{ij}E_{ij}`, :math:`w_{ij}=(i-j)^2/16^2`.

ECE is defined on the ordinal threshold probabilities:
:math:`\sum_b \frac{n_b}{n}|\mathrm{freq}_b - \mathrm{conf}_b|`.

A value that is undefined for the given rows, such as the correlation of a constant, is ``None``.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

N_CLASSES = 17
_THRESHOLDS = 1.0 + 0.5 * np.arange(N_CLASSES - 1)
BAND_RANGES: tuple[str, ...] = ("low", "mid", "high")


def band_range(bands: np.ndarray) -> np.ndarray:
    """``low`` up to 5.5, ``mid`` for 6.0-7.0 and ``high`` from 7.5."""
    return np.array(BAND_RANGES)[np.digitize(np.asarray(bands, dtype=float), [5.75, 7.25])]


def _aligned(*arrays: np.ndarray) -> list[np.ndarray]:
    result = [np.asarray(array, dtype=float) for array in arrays]
    if any(array.ndim != 1 or array.shape != result[0].shape for array in result):
        raise ValueError("inputs must be one-dimensional and have the same length")
    if not len(result[0]):
        raise ValueError("no rows to evaluate")
    if not all(np.isfinite(array).all() for array in result):
        raise ValueError("inputs must be finite")
    return result


def _class_index(bands: np.ndarray) -> np.ndarray:
    index = 2 * (bands - 1)
    whole = np.rint(index)
    if (np.abs(index - whole) > 1e-6).any() or whole.min() < 0 or whole.max() >= N_CLASSES:
        raise ValueError("bands must lie on 0.5 steps in [1, 9]")
    return whole.astype(int)


def quadratic_weighted_kappa(y: np.ndarray, predicted: np.ndarray) -> float | None:
    """None if both sides are one and the same constant, where kappa is 0/0."""
    y, predicted = _aligned(y, predicted)
    observed = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(observed, (_class_index(y), _class_index(predicted)), 1)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(y)
    steps = np.arange(N_CLASSES)
    weights = (steps[:, None] - steps) ** 2 / (N_CLASSES - 1) ** 2
    disagreement = (weights * expected).sum()
    return float(1 - (weights * observed).sum() / disagreement) if disagreement > 0 else None


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / norm, -1, 1)) if norm > 0 else None


def regression_metrics(
    y: np.ndarray, raw: np.ndarray, rounded: np.ndarray
) -> dict[str, float | None]:
    """RMSE and correlations use ``raw``; QWK and accuracies use ``rounded``."""
    y, raw, rounded = _aligned(y, raw, rounded)
    error, rounded_error = np.abs(raw - y), np.abs(rounded - y)
    return {
        "mae_raw": float(error.mean()),
        "mae_rounded": float(rounded_error.mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "qwk": quadratic_weighted_kappa(y, rounded),
        "pearson": _correlation(y, raw),
        "spearman": _correlation(rankdata(y), rankdata(raw)),
        "exact_acc": float((rounded_error < 1e-6).mean()),
        "within_half_acc": float((rounded_error <= 0.5 + 1e-6).mean()),
    }


def threshold_ece(probabilities: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float | None:
    """ECE over pooled (sample, threshold) pairs with equal-width bins.

    ``probabilities`` has shape (N, 16) and holds P(y > threshold). Rows with a missing
    probability or label are ignored; None if none is left.
    """
    probabilities, y = np.asarray(probabilities, dtype=float), np.asarray(y, dtype=float)
    if probabilities.shape != (len(y), len(_THRESHOLDS)):
        raise ValueError(f"expected shape {(len(y), len(_THRESHOLDS))}, got {probabilities.shape}")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    usable = np.isfinite(probabilities).all(axis=1) & np.isfinite(y)
    if not usable.any():
        return None
    confidence = probabilities[usable].ravel()
    if confidence.min() < 0 or confidence.max() > 1:
        raise ValueError("probabilities must lie in [0, 1]")
    outcome = (y[usable, None] > _THRESHOLDS).astype(float).ravel()
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    # n_b/n * |freq_b - conf_b| is |sum of (outcome - confidence) in b| / n.
    gaps = np.bincount(bins, weights=outcome - confidence, minlength=n_bins)
    return float(np.abs(gaps).sum() / len(confidence))


def interval_metrics(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, float]:
    """Share of labels inside the closed interval, and its mean width."""
    y, lower, upper = _aligned(y, lower, upper)
    if (lower > upper).any():
        raise ValueError("lower must not exceed upper")
    return {
        "coverage": float(((lower <= y) & (y <= upper)).mean()),
        "mean_width": float((upper - lower).mean()),
    }


def coverage_by_band(
    y: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> dict[str, dict[str, float | int | None]]:
    """Interval metrics given the true band range. An empty range has n = 0 and None values."""
    y, lower, upper = _aligned(y, lower, upper)
    ranges = band_range(y)
    result: dict[str, dict[str, float | int | None]] = {}
    for name in BAND_RANGES:
        rows = ranges == name
        values: dict[str, float | None] = {"coverage": None, "mean_width": None}
        if rows.any():
            values = dict(interval_metrics(y[rows], lower[rows], upper[rows]))
        result[name] = {"n": int(rows.sum()), **values}
    return result
