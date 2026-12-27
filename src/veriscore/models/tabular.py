r"""Level-1/2 tabular learners.

The LightGBM meta-feature is the expected band over classes:
:math:`\hat y = \sum_c c \cdot P(c\mid x)`, averaged over seeds.
Every meta-feature used for training rows must itself be out-of-fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from torch import nn

from veriscore.config import TabularConfig


def lgb_expected_value_oof(
    x: pd.DataFrame, y: np.ndarray, folds: np.ndarray, seeds: tuple[int, ...] = (42, 2024, 777)
) -> np.ndarray:
    """Produce `lgb_cls_pred`."""
    raise NotImplementedError(
        "TODO(Phase 4): 5-fold bagged multiclass; classes absent from a fold get probability 0"
    )


class OrdinalMLP(nn.Module):
    def __init__(self, in_features: int, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        raise NotImplementedError("TODO(Phase 4): MLP with a 16-threshold cumulative head")


def fit_predict_oof(
    name: str, x: pd.DataFrame, y: np.ndarray, folds: np.ndarray, config: TabularConfig
) -> np.ndarray:
    raise NotImplementedError(
        "TODO(Phase 4): dispatch by name; FoldSafeSelector inside the fold; GPU probe with CPU "
        "fallback; early stopping on an inner split; quantile models return (N, len(quantiles))"
    )
