"""Slice diagnostics by task type, band range, length bin and prompt cluster."""

from __future__ import annotations

import pandas as pd


def slice_metrics(predictions: pd.DataFrame, min_size: int = 20) -> pd.DataFrame:
    raise NotImplementedError("TODO(Phase 4): per-slice n, MAE, signed bias, coverage; flag n<min")
