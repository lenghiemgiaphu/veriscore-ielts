"""SHAP, token attribution and feedback tips. Attributions are model sensitivities, not causes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def tree_shap(model: Any, x: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError("TODO(Phase 5): TreeExplainer values with feature names")


def token_attributions(model: Any, tokenizer: Any, text: str) -> list[tuple[str, float]]:
    raise NotImplementedError("TODO(Phase 5): gradient-x-input on the overall expected band")


def bottleneck_tips(rubric: dict[str, float], features: dict[str, float]) -> list[str]:
    raise NotImplementedError(
        "TODO(Phase 5): suggestions for the weakest criteria, worded as heuristics with no "
        "promise of a +0.5 gain"
    )


def calibration_table(probabilities: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    raise NotImplementedError("TODO(Phase 5): reliability diagram data")
