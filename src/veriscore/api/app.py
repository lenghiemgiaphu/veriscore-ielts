"""FastAPI application.

Routes: POST /api/v1/predict, /api/v1/analyze, /api/v1/batch, /api/v1/batch/csv;
GET /api/v1/metrics and /api/v1/health, also available as /metrics and /health.

Without neural checkpoints the service still starts and reports a lower `model_tier`.
``VERISCORE_ARTIFACTS`` and ``VERISCORE_RUN`` choose the artifacts folder and the run to serve.
There is no authentication; put the service behind a proxy before exposing it.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from veriscore import __version__
from veriscore.api.schemas import (
    AnalyzeResponse,
    BatchRequest,
    BatchResponse,
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
)
from veriscore.api.service import RUBRIC, ScoringService
from veriscore.data.ingest import RUBRIC_COLUMNS, normalize_columns, prepare_frame

__all__ = ["ScoringService", "create_app"]

MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 500
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r", "\n", "＝", "＋", "－", "＠")


async def _limited_body(request: Request) -> bytes:
    """Read the body, stopping as soon as it is too large."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_CSV_BYTES:
            raise HTTPException(413, f"the CSV is larger than {MAX_CSV_BYTES // 2**20} MB")
    return bytes(body)


def _parse_csv(body: bytes) -> tuple[list[str], list[PredictRequest]]:
    """(IDs, requests). Same column names and aliases as the training data; labels are ignored."""
    try:
        raw = pd.read_csv(
            io.BytesIO(body), dtype=str, keep_default_na=False, encoding="utf-8-sig",
            nrows=MAX_CSV_ROWS + 1,
        )
    except UnicodeDecodeError:
        raise HTTPException(422, "the CSV is not valid UTF-8") from None
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        raise HTTPException(422, "the body is not a readable CSV") from None
    if not isinstance(raw.index, pd.RangeIndex):
        raise HTTPException(422, "some rows have more fields than the header")
    if len(raw) > MAX_CSV_ROWS:
        raise HTTPException(413, f"the CSV has more than {MAX_CSV_ROWS} rows")
    try:
        columns = normalize_columns(raw).drop(columns=["overall", *RUBRIC_COLUMNS], errors="ignore")
        prepared = prepare_frame(columns, require_target=False)
    except ValueError as error:  # missing or colliding columns, or no rows
        raise HTTPException(422, str(error)) from None
    problems = [f"row {i.row + 1}, {i.column}: {i.code}" for i in prepared.issues]
    requests = []
    if not problems:
        fields = ["prompt", "essay", "image_description", "task_type"]
        for number, row in enumerate(prepared.frame[fields].to_dict("records"), start=1):
            try:
                requests.append(PredictRequest(**row))
            except ValidationError as error:
                problems += [f"row {number}, {e['loc'][0]}: {e['msg']}" for e in error.errors()]
    if problems:
        raise HTTPException(422, problems[:20])
    return prepared.frame["id"].tolist(), requests


def _safe_cell(value: Any) -> Any:
    """Spreadsheets run text that starts like a formula; a leading apostrophe prevents that."""
    if isinstance(value, str) and value.lstrip(" ").startswith(_FORMULA_STARTS):
        return "'" + value
    return value


def _to_csv(ids: list[str], results: list[PredictResponse]) -> str:
    rows = []
    for row_id, result in zip(ids, results, strict=True):
        rubric = result.rubric.model_dump() if result.rubric else dict.fromkeys(RUBRIC)
        rows.append(
            {
                "id": row_id,
                "task_type": result.task_type,
                "overall": result.overall,
                "overall_raw": round(result.overall_raw, 4),
                **rubric,
                "lower": round(result.interval.lower, 4) if result.interval else None,
                "upper": round(result.interval.upper, 4) if result.interval else None,
                "model_tier": result.model_tier.value,
                "fallback_reason": result.fallback_reason,
                "warnings": " | ".join(result.warnings),
            }
        )
    return pd.DataFrame(rows).map(_safe_cell).to_csv(index=False, lineterminator="\r\n")


def create_app(artifacts_dir: Path | str | None = None, run: str | None = None) -> FastAPI:
    """Build the application and load the model once."""
    service = ScoringService(
        Path(artifacts_dir or os.environ.get("VERISCORE_ARTIFACTS") or "artifacts"),
        run or os.environ.get("VERISCORE_RUN") or None,
    )
    app = FastAPI(
        title="VeriScore-IELTS",
        version=__version__,
        description="Research prototype. Scores are estimates, not official IELTS results.",
    )
    app.state.service = service

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        # The default handler echoes the whole input, that is, the essays.
        detail = [{key: e[key] for key in ("type", "loc", "msg")} for e in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    # Plain functions run in a worker thread, so scoring does not block the event loop.
    @app.post("/api/v1/predict")
    def predict(request: PredictRequest) -> PredictResponse:
        return service.predict(request)

    @app.post("/api/v1/analyze")
    def analyze(request: PredictRequest) -> AnalyzeResponse:
        return service.analyze(request)

    @app.post("/api/v1/batch")
    def batch(request: BatchRequest) -> BatchResponse:
        return BatchResponse(results=service.predict_batch(request.items))

    @app.post(
        "/api/v1/batch/csv",
        response_class=Response,
        responses={200: {"content": {"text/csv": {"schema": {"type": "string"}}}}},
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"text/csv": {"schema": {"type": "string"}}},
            }
        },
    )
    async def batch_csv(request: Request) -> Response:
        """Score a CSV sent as the raw request body (UTF-8, columns `prompt` and `essay`)."""
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "text/csv":
            raise HTTPException(415, "send the CSV as the request body with type text/csv")
        body = await _limited_body(request)

        def score() -> str:
            ids, requests = _parse_csv(body)
            return _to_csv(ids, service.predict_batch(requests))

        return Response(
            await run_in_threadpool(score),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="scores.csv"'},
        )

    @app.get("/api/v1/metrics")
    @app.get("/metrics", include_in_schema=False)
    def metrics() -> MetricsResponse:
        return service.metrics()

    @app.get("/api/v1/health")
    @app.get("/health", include_in_schema=False)
    def health() -> HealthResponse:
        return service.health()

    return app
