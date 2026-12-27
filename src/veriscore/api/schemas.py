"""Request and response models for the HTTP API."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

TaskType = Literal["task1", "task2"]
Band = Annotated[float, Field(ge=1.0, le=9.0, multiple_of=0.5)]
RawBand = Annotated[float, Field(ge=1.0, le=9.0)]
# Kept exactly as sent, because the character spans in responses index this text.
NonBlank = Annotated[str, StringConstraints(pattern=r"\S", max_length=20_000)]


class ModelTier(str, Enum):
    FULL_ENSEMBLE = "full_ensemble"
    TABULAR_ONLY = "tabular_only"
    HEURISTIC_FALLBACK = "heuristic_fallback"


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class PredictRequest(_Schema):
    prompt: NonBlank
    essay: NonBlank
    image_description: str = Field("", max_length=20_000)
    task_type: TaskType | None = None


class RubricScores(_Schema):
    tr: Band
    cc: Band
    lr: Band
    gra: Band


class Interval(_Schema):
    lower: RawBand
    upper: RawBand
    nominal_coverage: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _ordered(self) -> Interval:
        if self.lower > self.upper:
            raise ValueError("lower must not exceed upper")
        return self


class _Tiered(_Schema):
    model_tier: ModelTier
    fallback_reason: str | None = None

    @model_validator(mode="after")
    def _reason_required(self) -> _Tiered:
        if self.model_tier != ModelTier.FULL_ENSEMBLE and not self.fallback_reason:
            raise ValueError("fallback_reason is required for non-full tiers")
        return self


class PredictResponse(_Tiered):
    task_type: TaskType
    overall: Band
    overall_raw: RawBand
    rubric: RubricScores | None = None
    interval: Interval | None = None
    warnings: list[str] = Field(default_factory=list)
    model_name: str | None = None  # config name of the run that produced the model
    latency_ms: float | None = Field(None, ge=0)


class NumberCheck(_Schema):
    text: str
    value: float
    kind: Literal["number", "percentage", "year"]
    supported: bool
    start: int = Field(ge=0)  # character span in the essay as sent
    end: int = Field(ge=0)


class FactualReport(_Schema):
    precision: float | None = Field(None, ge=0, le=1)
    recall: float | None = Field(None, ge=0, le=1)
    numbers: list[NumberCheck] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)  # in the description, not in the essay
    trend_agreement: float | None = Field(None, ge=0, le=1)


class TokenAttribution(_Schema):
    token: str
    score: float
    start: int = Field(ge=0)  # character span in the essay as sent
    end: int = Field(ge=0)


class FeatureContribution(_Schema):
    """Additive share of one feature in the score, in bands. A model sensitivity, not a cause."""

    feature: str
    value: float
    contribution: float


class AnalyzeResponse(_Tiered):
    prediction: PredictResponse
    features: dict[str, float]
    factual: FactualReport | None = None
    attributions: list[TokenAttribution] = Field(default_factory=list)
    contributions: list[FeatureContribution] = Field(default_factory=list)  # largest first
    tips: list[str] = Field(default_factory=list)


class BatchRequest(_Schema):
    items: list[PredictRequest] = Field(min_length=1, max_length=64)


class BatchResponse(_Schema):
    results: list[PredictResponse]


class MetricsResponse(_Schema):
    """`metrics` is empty until a real evaluation run has written results."""

    available: bool
    metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    source_path: str | None = None


class HealthResponse(_Tiered):
    status: Literal["ok", "degraded"]
    version: str
    device: str
