"""Slice diagnostics by task type, band range, length bin and prompt cluster."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from veriscore.evaluation.metrics import BAND_RANGES, band_range

SLICE_COLUMNS: tuple[str, ...] = (
    "slice_type", "slice", "n", "mae", "bias", "coverage", "small",
)


def _slices(frame: pd.DataFrame) -> Iterator[tuple[str, str, np.ndarray]]:
    """(type, name, row mask) for every non-empty slice."""
    task = frame["task_type"].to_numpy()
    for name in sorted(set(task)):
        yield "task_type", str(name), task == name

    overall = frame["overall"].to_numpy(dtype=float)
    for band in np.unique(overall):
        yield "band", f"{band:.1f}", overall == band
    ranges = band_range(overall)
    for name in BAND_RANGES:
        yield "band_range", name, ranges == name

    words = frame["word_count"].to_numpy(dtype=float)
    # Equal lengths always share a bin, so ties or few rows give fewer than four bins.
    quartile = np.searchsorted(np.quantile(words, [0.25, 0.5, 0.75]), words, side="left")
    for index in np.unique(quartile):
        rows = quartile == index
        name = f"Q{index + 1} ({words[rows].min():.0f}-{words[rows].max():.0f} words)"
        yield "word_count", name, rows

    group = frame["group"].to_numpy()
    for cluster in sorted(set(group.tolist())):
        yield "prompt_cluster", str(cluster), group == cluster


def slice_metrics(predictions: pd.DataFrame, min_size: int = 20) -> pd.DataFrame:
    """One row per non-empty slice; ``small`` marks slices with fewer than ``min_size`` rows.

    ``mae`` and ``bias`` (prediction minus truth) use the unrounded prediction. ``coverage`` is NaN
    without interval columns. Bias by true band includes regression to the mean: any imperfect
    model over-scores low bands and under-scores high ones.
    """
    needed = ("overall", "raw", "task_type", "word_count", "group")
    absent = [name for name in needed if name not in predictions]
    if absent:
        raise ValueError(f"missing column(s): {absent}")
    if predictions.empty:
        raise ValueError("no rows to evaluate")
    truth = predictions["overall"].to_numpy(dtype=float)
    error = predictions["raw"].to_numpy(dtype=float) - truth
    covered = None
    if {"lower", "upper"} <= set(predictions):
        lower, upper = (predictions[name].to_numpy(dtype=float) for name in ("lower", "upper"))
        covered = (lower <= truth) & (truth <= upper)
    rows = []
    for slice_type, name, mask in _slices(predictions):
        n = int(mask.sum())
        if n:
            coverage = float(covered[mask].mean()) if covered is not None else np.nan
            mae, bias = float(np.abs(error[mask]).mean()), float(error[mask].mean())
            rows.append((slice_type, name, n, mae, bias, coverage, n < min_size))
    return pd.DataFrame(rows, columns=list(SLICE_COLUMNS))
