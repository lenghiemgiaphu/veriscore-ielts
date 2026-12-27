"""FastAPI application.

Routes: POST /api/v1/predict, /api/v1/analyze, /api/v1/batch; GET /metrics, /health.
Without neural checkpoints the service still starts and reports a lower `model_tier`.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from veriscore.api.schemas import AnalyzeResponse, PredictRequest, PredictResponse


class ScoringService:
    def __init__(self, artifacts_dir: Path = Path("artifacts")) -> None:
        raise NotImplementedError("TODO(Phase 5): discover artifacts and select model_tier")

    def predict(self, request: PredictRequest) -> PredictResponse:
        raise NotImplementedError("TODO(Phase 5): score; set fallback_reason when degraded")

    def analyze(self, request: PredictRequest) -> AnalyzeResponse:
        raise NotImplementedError("TODO(Phase 5): features, factual report, attributions, tips")


def create_app(artifacts_dir: Path = Path("artifacts")) -> FastAPI:
    raise NotImplementedError("TODO(Phase 5): wire routes using the schemas module")
