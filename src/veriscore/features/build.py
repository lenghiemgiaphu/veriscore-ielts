"""Assemble the feature table. Every value depends on its own row only, so nothing is fitted."""

from __future__ import annotations

import numpy as np
import pandas as pd

from veriscore.config import FeatureConfig
from veriscore.features.factual import extract_factual_features
from veriscore.features.legacy import (
    NEURAL_FEATURE,
    extract_base_features,
    pairwise_interactions,
)
from veriscore.features.linguistic import extract_linguistic_features


def build_features(
    frame: pd.DataFrame, config: FeatureConfig, neural_predictions: np.ndarray | None = None
) -> pd.DataFrame:
    """One row per essay, in the order and with the index of ``frame``.

    ``neural_predictions`` become the golden feature ``deberta_pred`` and must be out-of-fold for
    training rows. Without them the column and its interactions do not exist.
    """
    rows = []
    for essay, prompt, image in zip(
        frame["essay"], frame["prompt"], frame["image_description"], strict=True
    ):
        row: dict[str, float] = {}
        if config.legacy:
            row |= extract_base_features(essay, prompt)
        if config.linguistic:
            row |= extract_linguistic_features(essay, prompt)
        if config.factual:
            row |= extract_factual_features(essay, image)
        rows.append(row)
    features = pd.DataFrame(rows, index=frame.index)
    if neural_predictions is not None:
        features[NEURAL_FEATURE] = np.asarray(neural_predictions, dtype=float)
    if config.legacy:
        interactions = pairwise_interactions(features, mode=config.interactions)
        features = pd.concat([features, interactions], axis=1)
    if features.shape[1] == 0:
        raise ValueError("every feature group is disabled")
    return features
