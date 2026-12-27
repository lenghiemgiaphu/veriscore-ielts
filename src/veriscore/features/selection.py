"""Fold-safe feature preprocessing. `fit` sees training-fold rows only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FoldSafeSelector(TransformerMixin, BaseEstimator):
    """Median imputation, quantile clipping, variance filter, then correlation pruning.

    Clipping comes before the variance filter because it can flatten a column whose only variation
    was a few outliers. Of each pair with ``|r|`` above the threshold, the later column is dropped.
    Infinite values are treated as missing.
    """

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
        if x.empty:
            raise ValueError("cannot fit on an empty frame")
        if not x.columns.is_unique:
            raise ValueError("feature names must be unique")
        numeric = self._numeric(x)
        numeric = numeric.loc[:, numeric.notna().any()]
        medians = numeric.median()
        filled = numeric.fillna(medians)
        lower, upper = (filled.quantile(q) for q in self.clip_quantiles)
        clipped = filled.clip(lower, upper, axis=1)
        clipped = clipped.loc[:, clipped.var(ddof=0) > self.variance_threshold]
        if clipped.shape[1] == 0:
            raise ValueError("no feature varies in the training rows")

        kept = self._uncorrelated(clipped)
        self.feature_names_in_ = np.asarray(x.columns, dtype=object)
        self.n_features_in_ = x.shape[1]
        self.columns_ = kept
        self.medians_ = medians[kept]
        self.lower_, self.upper_ = lower[kept], upper[kept]
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_")
        absent = [name for name in self.columns_ if name not in x]
        if absent:
            raise ValueError(f"missing feature column(s): {absent}")
        numeric = self._numeric(x[self.columns_])
        return numeric.fillna(self.medians_).clip(self.lower_, self.upper_, axis=1)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        check_is_fitted(self, "columns_")
        return np.asarray(self.columns_, dtype=object)

    @staticmethod
    def _numeric(x: pd.DataFrame) -> pd.DataFrame:
        return x.astype(float).replace([np.inf, -np.inf], np.nan)

    def _uncorrelated(self, x: pd.DataFrame) -> list[str]:
        values = x.to_numpy()
        standardized = (values - values.mean(axis=0)) / values.std(axis=0)
        correlation = np.abs(standardized.T @ standardized) / len(x)
        kept: list[int] = []
        for column in range(x.shape[1]):
            # The tolerance keeps rounding noise from deciding exact duplicates at threshold 1.
            if not (correlation[column, kept] > self.collinearity_threshold - 1e-12).any():
                kept.append(column)
        return [x.columns[i] for i in kept]
