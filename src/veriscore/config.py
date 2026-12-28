"""Typed configuration. YAML files may `extends:` a parent file; mappings are deep-merged."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    csv_path: Path = Path("data/sample_essays.csv")
    artifacts_dir: Path = Path("artifacts")
    rare_class_min: int = Field(5, ge=2)
    prompt_similarity_threshold: float = Field(0.9, gt=0, le=1)
    near_duplicate_threshold: float = Field(0.85, gt=0, le=1)
    rubric_min_coverage: float = Field(0.5, gt=0, le=1)
    numeric_precision_floor: float = Field(0.5, ge=0, le=1)


class CVConfig(_Strict):
    n_splits: int = Field(5, ge=2)
    seed: int = 42
    tracks: list[Literal["A", "B"]] = Field(default_factory=lambda: ["A", "B"], min_length=1)


class FeatureConfig(_Strict):
    legacy: bool = True
    linguistic: bool = True
    factual: bool = True
    interactions: Literal["legacy", "guarded"] = "guarded"
    variance_threshold: float = Field(1e-8, ge=0)
    clip_quantiles: tuple[float, float] = (0.005, 0.995)
    collinearity_threshold: float = Field(0.98, gt=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> FeatureConfig:
        lo, hi = self.clip_quantiles
        if not 0 <= lo < hi <= 1:
            raise ValueError("clip_quantiles must satisfy 0 <= low < high <= 1")
        return self


class NeuralConfig(_Strict):
    enabled: bool = True
    backbone: str = "microsoft/deberta-v3-large"
    max_length: int = Field(1024, ge=32, le=8192)
    pooling: list[Literal["weighted_layer", "attention", "masked_mean"]] = Field(
        default_factory=lambda: ["attention"], min_length=1
    )
    last_n_layers: int = Field(4, ge=1)
    multi_sample_dropout: int = Field(5, ge=1)
    dropout: float = Field(0.2, ge=0, lt=1)
    head: Literal["cumulative", "coral", "corn"] = "cumulative"
    epochs: int = Field(4, ge=1)
    batch_size: int = Field(4, ge=1)
    grad_accum_steps: int = Field(4, ge=1)
    encoder_lr: float = Field(1e-5, gt=0)
    head_lr: float = Field(5e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    llrd: float = Field(0.9, gt=0, le=1)
    warmup_ratio: float = Field(0.1, ge=0, lt=1)
    max_grad_norm: float = Field(1.0, gt=0)
    gradient_checkpointing: bool = True
    # "inner_val" selects the epoch on rows held out of the training fold, so the scored fold
    # stays unseen. "val_fold" selects on the scored fold and makes its OOF scores optimistic.
    checkpoint_selection: Literal["inner_val", "val_fold"] = "inner_val"
    inner_val_fraction: float = Field(0.15, gt=0, lt=0.5)
    early_stopping_patience: int = Field(2, ge=1)
    # False deletes the weights of a fold once its held-out rows are scored. Results, resuming and
    # ablations still work, but the run cannot score new essays.
    keep_checkpoints: bool = True


class LossConfig(_Strict):
    sub_score_weight: float = Field(0.5, ge=0)
    huber_weight: float = Field(0.1, ge=0)
    monotonicity_weight: float = Field(0.1, ge=0)
    coupling_weight: float = Field(0.2, ge=0)
    uncertainty_weighting: bool = False


class AWPConfig(_Strict):
    enabled: bool = True
    adv_lr: float = Field(1e-4, gt=0)
    adv_eps: float = Field(1e-2, gt=0)
    start_epoch: int = Field(1, ge=0)


class TabularConfig(_Strict):
    models: list[
        Literal[
            "xgboost_mae", "xgboost_quantile", "lightgbm_mae", "lightgbm_multiclass",
            "lightgbm_quantile", "catboost_mae", "ridge", "elasticnet", "ordinal_mlp",
        ]
    ] = Field(min_length=1)
    lgb_meta_seeds: list[int] = Field(default_factory=lambda: [42, 2024, 777], min_length=1)
    quantiles: list[float] = Field(default_factory=lambda: [0.05, 0.5, 0.95])
    use_gpu: Literal["auto", "always", "never"] = "auto"
    learning_rate: float = Field(0.01, gt=0)
    n_estimators: int = Field(2000, ge=1)
    early_stopping_rounds: int = Field(100, ge=1)


class EnsembleConfig(_Strict):
    method: Literal["slsqp"] = "slsqp"
    objective: Literal["mae", "mae_qwk"] = "mae"
    rounding: list[Literal["half_up", "opt_rounder"]] = Field(
        default_factory=lambda: ["half_up"], min_length=1
    )
    neural_runs: list[str] = Field(default_factory=list)


class ConformalConfig(_Strict):
    method: Literal["cv_plus"] = "cv_plus"
    alpha: float = Field(0.10, gt=0, lt=0.5)
    locally_adaptive: bool = True


class EvaluationConfig(_Strict):
    bootstrap_samples: int = Field(2000, ge=10)
    ece_bins: int = Field(10, ge=2)
    reference_model: str = "baseline_v1"


class RuntimeConfig(_Strict):
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    precision: Literal["auto", "fp32", "fp16", "bf16"] = "auto"
    num_workers: int = Field(2, ge=0)


class ProjectConfig(_Strict):
    name: str
    seed: int = 42
    data: DataConfig
    cv: CVConfig
    features: FeatureConfig
    neural: NeuralConfig
    losses: LossConfig
    awp: AWPConfig
    tabular: TabularConfig
    ensemble: EnsembleConfig
    conformal: ConformalConfig
    evaluation: EvaluationConfig
    runtime: RuntimeConfig


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path, seen: frozenset[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular 'extends' chain at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(_read_yaml(path.parent / parent, seen | {path}), raw)


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML config. Data paths are relative to the working dir."""
    return ProjectConfig.model_validate(_read_yaml(Path(path), frozenset()))
