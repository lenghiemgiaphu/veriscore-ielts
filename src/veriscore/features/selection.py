"""Fold-safe feature preprocessing. `fit` sees training-fold rows only."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FoldSafeSelector(BaseEstimator, TransformerMixin):
    """Median imputation, variance filter, quantile clipping, then correlation pruning."""

    def __init__(
        self,
        variance_threshold: float = 1e-8,
        clip_quantiles: tuple[float, float] = (0.005, 0.995),
        collinearity_threshold: float = 0.98,
    ) -> None:
        self.variance_threshold = variance_threshold
        self.clip_quantiles = clip_quantiles
        self.collinearity_threshold = collinearity_threshold

    def fit(self, x: pd.DataFrame, y: object = None) -> FoldSafeSelector:
        raise NotImplementedError(
            "TODO(Phase 2): learn medians, bounds, kept columns; drop the later of each pair "
            "with |r| above threshold"
        )

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("TODO(Phase 2): apply fitted state; fail on missing columns")
