"""Fold training and out-of-fold inference.

Note: selecting the best epoch on the fold that is later scored makes that fold's OOF
optimistic. Report it, or select on an inner split of the training folds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from veriscore.config import ProjectConfig


@dataclass(frozen=True)
class NeuralOOF:
    ids: list[str]
    predictions: np.ndarray  # (N, 5), bands in TARGETS order
    checkpoint_paths: list[Path]


def train_fold(
    train: pd.DataFrame, valid: pd.DataFrame, config: ProjectConfig, fold: int, out_dir: Path
) -> Path:
    raise NotImplementedError(
        "TODO(Phase 3): seed; torch.amp autocast/GradScaler; accumulation, warmup, AWP, grad "
        "clipping; save the best checkpoint by validation MAE and return its path"
    )


def predict(checkpoint: Path, frame: pd.DataFrame, config: ProjectConfig) -> np.ndarray:
    raise NotImplementedError("TODO(Phase 3): load the checkpoint from disk, eval, no_grad")


def run_cv(frame: pd.DataFrame, folds: pd.DataFrame, config: ProjectConfig) -> NeuralOOF:
    raise NotImplementedError(
        "TODO(Phase 3): per fold train, reload best checkpoint, then OOF infer; save parquet"
    )
