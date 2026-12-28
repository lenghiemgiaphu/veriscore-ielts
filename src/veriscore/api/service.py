r"""Scoring service used by the HTTP API and, directly, by the dashboard.

**Which run is served.** Finished runs are read from ``experiments/<run>/track_<a|b>/`` below the
artifacts folder. A named run is the only candidate. Otherwise a full ensemble whose neural
checkpoints all load comes first, then a tabular-only run; within a tier ``ensemble_stack``,
``v2_*``, ``baseline_v1``, then by name. Ablation runs (``__`` in the name) and runs on too few
essays are never picked automatically. Track B is preferred: its interval and blend were estimated
on prompts the models had not seen, which is what a service receives.

**Memory.** Neural checkpoints are loaded once, at start, and stay in memory: about 4 bytes per
parameter for every fold of every neural run. Five folds of a 435M-parameter encoder need roughly
9 GB. The hash check also reads each weight file completely, so starting takes a while.

**Without a usable run** the score comes from :func:`heuristic_band`, a hand-written rule. It was
never fitted or validated and only keeps the service and the dashboard usable for demonstration.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from veriscore import __version__
from veriscore.api.schemas import (
    AnalyzeResponse,
    FactualReport,
    FeatureContribution,
    HealthResponse,
    Interval,
    MetricsResponse,
    ModelTier,
    NumberCheck,
    PredictRequest,
    PredictResponse,
    RubricScores,
    TaskType,
    TokenAttribution,
)
from veriscore.calibration.rounding import round_half_up_band
from veriscore.config import FeatureConfig, ProjectConfig
from veriscore.data.ingest import infer_task_type
from veriscore.data.splits import Track
from veriscore.features.factual import GroundingResult, ground
from veriscore.features.linguistic import mtld
from veriscore.features.text import STOPWORDS, paragraphs, sentences, tokens
from veriscore.models.losses import TARGETS
from veriscore.models.train_neural import (
    Checkpoint,
    CheckpointError,
    WeightsDiscardedError,
    checkpoint_hash,
)
from veriscore.pipeline import BundleError, ScoredRows, ScoringBundle, feature_table, load_bundle
from veriscore.utils.hw import detect_hardware

logger = logging.getLogger(__name__)

RUBRIC = TARGETS[1:]
MIN_WORDS: dict[TaskType, int] = {"task1": 150, "task2": 250}
TOP_CONTRIBUTIONS = 15
_VERY_SHORT = 30
# Function words make up roughly 40-50% of running English text.
_MIN_STOPWORD_SHARE = 0.2
_DEFAULT_PRECISION_FLOOR = 0.5

HEURISTIC_WARNING = (
    "No trained model is loaded. This score comes from a hand-written rule that was never fitted "
    "or validated. Do not use it to judge an essay."
)
SMALL_SAMPLE_WARNING = (
    "The loaded model was trained on too few essays for its scores to mean anything."
)


def heuristic_band(essay: str, task_type: TaskType) -> float:
    """Placeholder score in [1, 9] from length, vocabulary variety and structure.

    ``3 + 2.5 * length + 1 * variety + 0.5 * paragraphs + 0.5 * sentence length``, each part in
    [0, 1]. The constants are guesses, so no accuracy can be claimed for the result.
    """
    words = tokens(essay)
    length = min(len(words) / MIN_WORDS[task_type], 1.0)
    variety = float(np.clip((mtld([word.lower() for word in words]) - 30) / 70, 0, 1)) * length
    layout = min(len(paragraphs(essay)) / 4, 1.0)
    per_sentence = len(words) / max(len(sentences(essay)), 1)
    flow = float(np.clip((per_sentence - 5) / 10, 0, 1)) if per_sentence <= 35 else 0.0
    return float(np.clip(3 + 2.5 * length + variety + 0.5 * layout + 0.5 * flow, 1, 9))


def _finite(values: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in values.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


def _newline_offsets(text: str) -> list[int]:
    """Position in ``text`` of each character of ``normalize_newlines(text)``, plus the end."""
    offsets = [
        i for i, char in enumerate(text) if not (char == "\n" and i and text[i - 1] == "\r")
    ]
    return [*offsets, len(text)]


def _run_rank(name: str) -> tuple[int, str]:
    if name == "ensemble_stack":
        return 0, name
    if name.startswith("v2_"):
        return 1, name
    return (2 if name == "baseline_v1" else 3), name


class ScoringService:
    """Loads one run at construction. The scoring methods may be called from several threads."""

    def __init__(self, artifacts_dir: Path = Path("artifacts"), run: str | None = None) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.bundle: ScoringBundle | None = None
        self.run_name: str | None = None
        self.config: ProjectConfig | None = None
        self.small_sample = False
        self._neural: dict[str, list[Checkpoint]] = {}
        self._neural_lock = threading.Lock()  # one neural batch at a time bounds GPU memory
        self.tier, self.fallback_reason = self._select(run)

    # --- Selection -----------------------------------------------------------------------------

    def _reports(self) -> list[tuple[str, Track, dict[str, Any]]]:
        """(run, track, metrics.json) for every readable finished run."""
        found = []
        for path in sorted(self.artifacts_dir.glob("experiments/*/track_[ab]/metrics.json")):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("skipping unreadable %s", path)
                continue
            if isinstance(report, dict):
                track: Track = "A" if path.parent.name == "track_a" else "B"
                found.append((path.parent.parent.name, track, report))
        return found

    def _select(self, run: str | None) -> tuple[ModelTier, str | None]:
        reports = self._reports()
        if run is not None:
            reports = [item for item in reports if item[0] == run]
            if not reports:
                return ModelTier.HEURISTIC_FALLBACK, f"run '{run}' has no finished experiment"
        else:
            reports = [
                item for item in reports
                if "__" not in item[0] and item[2].get("small_sample") is False
            ]
            if not reports:
                return ModelTier.HEURISTIC_FALLBACK, "no trained model was found"

        def rank(item: tuple[str, Track, dict[str, Any]]) -> tuple[Any, ...]:
            name, track, report = item
            full = report.get("model_tier") == ModelTier.FULL_ENSEMBLE.value
            return not full, _run_rank(name), track != "B"

        problems: list[str] = []
        for name, track, report in sorted(reports, key=rank):
            label = f"{name} (track {track})"
            try:
                bundle = load_bundle(self.artifacts_dir, name, track)
                config = ProjectConfig.model_validate(report["config"])
            except BundleError as error:
                logger.warning("%s", error)
                problems.append(f"{label}: the model file is missing or failed its integrity check")
                continue
            except Exception:  # unpickling can raise anything, e.g. after a library upgrade
                logger.exception("cannot load %s", label)
                problems.append(f"{label}: the model file could not be loaded")
                continue
            try:
                neural = self._load_neural(bundle)
            except WeightsDiscardedError:
                problems.append(f"{label}: its neural weights were not kept after training")
                continue
            except Exception as error:
                logger.warning("cannot load the neural checkpoints of %s: %s", label, error)
                problems.append(
                    f"{label}: neural checkpoints are missing, changed or could not be loaded"
                )
                continue
            self.bundle, self.config, self.run_name, self._neural = bundle, config, name, neural
            self.small_sample = report.get("small_sample") is not False
            if bundle.tier is ModelTier.FULL_ENSEMBLE:
                return bundle.tier, None
            own = report.get("fallback_reason") or "this run has no neural model"
            return bundle.tier, "; ".join([*problems, own])
        return ModelTier.HEURISTIC_FALLBACK, "; ".join(problems)

    def _checkpoint_path(self, run: str, track: Track, fold: int) -> Path:
        return self.artifacts_dir / "neural" / run / f"track_{track.lower()}" / f"fold_{fold}"

    def _load_neural(self, bundle: ScoringBundle) -> dict[str, list[Checkpoint]]:
        paths = {
            run: [self._checkpoint_path(run, bundle.track, part.fold) for part in bundle.folds]
            for run in bundle.neural_runs
        }
        # Look at every manifest first, so a wrong run fails before gigabytes are read.
        for run, folds in paths.items():
            for path, expected in zip(folds, bundle.checkpoint_hashes[run], strict=True):
                found = checkpoint_hash(path)
                if found is None:
                    raise CheckpointError(f"{path} has no finished checkpoint")
                if found != expected:
                    raise CheckpointError(f"{path} is not the checkpoint this stack was built on")
        return {run: [Checkpoint(path) for path in folds] for run, folds in paths.items()}

    # --- Scoring -------------------------------------------------------------------------------

    @staticmethod
    def _frame(requests: list[PredictRequest]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": [str(i) for i in range(len(requests))],
                "task_type": [
                    r.task_type or infer_task_type(r.prompt, r.image_description) for r in requests
                ],
                "prompt": [r.prompt for r in requests],
                "image_description": [r.image_description for r in requests],
                "essay": [r.essay for r in requests],
            }
        )

    def _neural_bands(self, frame: pd.DataFrame) -> dict[str, list[np.ndarray]]:
        with self._neural_lock:
            return {
                run: [checkpoint.predict(frame).bands for checkpoint in folds]
                for run, folds in self._neural.items()
            }

    def _score(self, frame: pd.DataFrame, neural: dict[str, list[np.ndarray]]) -> ScoredRows:
        if self.bundle is not None:
            return self.bundle.score(frame, neural)
        raw = np.array(
            [heuristic_band(e, t) for e, t in zip(frame["essay"], frame["task_type"], strict=True)]
        )
        return ScoredRows(raw, round_half_up_band(raw), raw, raw, None)

    def _warnings(self, row: pd.Series, has_rubric: bool) -> list[str]:
        found = []
        if self.bundle is None:
            found.append(HEURISTIC_WARNING)
        elif not has_rubric:
            found.append("The loaded model does not score the four criteria.")
        if self.bundle is not None and self.small_sample:
            found.append(SMALL_SAMPLE_WARNING)

        words = tokens(row["essay"])
        minimum = MIN_WORDS[row["task_type"]]
        if len(words) < _VERY_SHORT:
            found.append(f"The essay has only {len(words)} words, too few to score meaningfully.")
        else:
            if len(words) < minimum:
                found.append(
                    f"The essay has {len(words)} words; the task asks for at least {minimum}."
                )
            if sum(w.lower() in STOPWORDS for w in words) < _MIN_STOPWORD_SHARE * len(words):
                found.append("The text does not look like ordinary English prose.")

        if row["task_type"] == "task1":
            if not row["image_description"].strip():
                found.append("Without a description of the visual, figures cannot be checked.")
            else:
                found.extend(self._figure_warnings(ground(row["essay"], row["image_description"])))
        return found

    def _figure_warnings(self, result: GroundingResult) -> list[str]:
        if result.recall is None:
            return ["The visual description contains no figures to check against."]
        floor = _DEFAULT_PRECISION_FLOOR
        if self.config is not None:
            floor = self.config.data.numeric_precision_floor
        if result.precision is not None and result.precision < floor:
            return [
                f"Only {result.precision:.0%} of the distinct figures in the essay appear in the "
                "visual description."
            ]
        return []

    def _predict(
        self, requests: list[PredictRequest]
    ) -> tuple[pd.DataFrame, dict[str, list[np.ndarray]], ScoredRows, list[PredictResponse]]:
        started = time.perf_counter()
        frame = self._frame(requests)
        neural = self._neural_bands(frame)
        scored = self._score(frame, neural)
        warnings = [self._warnings(row, scored.rubric is not None) for _, row in frame.iterrows()]
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        responses = []
        for i, task_type in enumerate(frame["task_type"]):
            rubric = interval = None
            if scored.rubric is not None:
                bands = round_half_up_band(scored.rubric[i]).tolist()
                rubric = RubricScores(**dict(zip(RUBRIC, bands, strict=True)))
            if self.bundle is not None:
                interval = Interval(
                    lower=float(scored.lower[i]),
                    upper=float(scored.upper[i]),
                    nominal_coverage=1 - self.bundle.conformal.alpha,
                )
            responses.append(
                PredictResponse(
                    model_tier=self.tier,
                    fallback_reason=self.fallback_reason,
                    task_type=task_type,
                    overall=float(scored.rounded[i]),
                    overall_raw=float(scored.raw[i]),
                    rubric=rubric,
                    interval=interval,
                    warnings=warnings[i],
                    model_name=self.run_name,
                    latency_ms=elapsed,
                )
            )
        return frame, neural, scored, responses

    def predict(self, request: PredictRequest) -> PredictResponse:
        return self._predict([request])[3][0]

    def predict_batch(self, requests: list[PredictRequest]) -> list[PredictResponse]:
        """Scores in input order. ``latency_ms`` is the time of the whole batch."""
        return self._predict(requests)[3] if requests else []

    def analyze(self, request: PredictRequest) -> AnalyzeResponse:
        """Prediction plus features, figure check, attributions and tips.

        Token attributions explain the first fold of the first neural run, not the whole ensemble.
        """
        from veriscore.evaluation.explain import (
            bottleneck_tips,
            explain_bundle,
            token_attributions,
        )

        frame, neural, scored, (prediction,) = self._predict([request])
        settings = self.bundle.features if self.bundle else FeatureConfig()
        table = feature_table(
            frame, settings, {run: np.mean(folds, axis=0) for run, folds in neural.items()}
        )
        features = _finite(table.iloc[0].to_dict())

        contributions: list[FeatureContribution] = []
        attributions: list[TokenAttribution] = []
        if self.bundle is not None:
            shares = explain_bundle(self.bundle, frame, neural).values.iloc[0]
            values = self._stack_features(frame, neural) | features
            for name in shares.abs().sort_values(ascending=False).index:
                share = float(shares[name])
                if share and name in values and len(contributions) < TOP_CONTRIBUTIONS:
                    contributions.append(
                        FeatureContribution(feature=name, value=values[name], contribution=share)
                    )
            for run in self.bundle.neural_runs[:1]:
                with self._neural_lock:
                    spans = token_attributions(self._neural[run][0], frame.iloc[0], self.config)
                attributions = [
                    TokenAttribution(token=token, score=score, start=start, end=end)
                    for token, score, start, end in spans
                ]
        rubric = None
        if scored.rubric is not None:
            rubric = dict(zip(RUBRIC, scored.rubric[0].tolist(), strict=True))
        return AnalyzeResponse(
            model_tier=self.tier,
            fallback_reason=self.fallback_reason,
            prediction=prediction,
            features=features,
            factual=self._factual(request, prediction.task_type),
            attributions=attributions,
            contributions=contributions,
            tips=bottleneck_tips(rubric, features),
        )

    def _stack_features(
        self, frame: pd.DataFrame, neural: dict[str, list[np.ndarray]]
    ) -> dict[str, float]:
        """Fold means of the inputs of the stack, which include features it computes itself."""
        rows = []
        for k, part in enumerate(self.bundle.folds):
            bands = {run: folds[k] for run, folds in neural.items()}
            x = feature_table(frame, self.bundle.features, bands)
            rows.append(part.preprocessor.transform(x).iloc[0])
        return _finite(pd.concat(rows, axis=1).mean(axis=1).to_dict())

    @staticmethod
    def _factual(request: PredictRequest, task_type: TaskType) -> FactualReport | None:
        """Figure check for Task 1, or None without a description that contains figures."""
        if task_type != "task1" or not request.image_description.strip():
            return None
        result = ground(request.essay, request.image_description)
        if result.recall is None:
            return None
        offsets = _newline_offsets(request.essay)
        return FactualReport(
            precision=result.precision,
            recall=result.recall,
            trend_agreement=result.trend_agreement,
            missing=[mention.text for mention in result.missing],
            numbers=[
                NumberCheck(
                    text=mention.text,
                    value=mention.value,
                    kind=mention.kind,
                    supported=supported,
                    start=offsets[mention.start],
                    end=offsets[mention.end],
                )
                for mention, supported in result.mentions
            ],
        )

    # --- Status --------------------------------------------------------------------------------

    def metrics(self) -> MetricsResponse:
        """Numbers written by finished runs. Runs on too few essays are left out."""
        result = {}
        for name, track, report in self._reports():
            if report.get("small_sample") is not False:
                continue
            comparison = report.get("comparison") or {}
            values = {
                **(report.get("metrics") or {}).get("half_up", {}),
                **{
                    key: value for key, value in (report.get("intervals") or {}).items()
                    if key != "by_band"
                },
                "n_rows": report.get("n_rows"),
            }
            for run, neural in (report.get("neural") or {}).items():
                values[f"ece_{run}"] = neural.get("ece")
            for kind in ("mae_raw", "mae_rounded"):
                if kind in comparison:
                    lower, upper = comparison[kind]["ci_95"]
                    values |= {
                        f"{kind}_vs_reference": comparison[kind]["difference"],
                        f"{kind}_vs_reference_ci_lower": lower,
                        f"{kind}_vs_reference_ci_upper": upper,
                    }
            result[f"{name}/track_{track.lower()}"] = _finite(values)
        return MetricsResponse(
            available=bool(result),
            metrics=result,
            source_path="experiments/*/track_*/metrics.json" if result else None,
        )

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok" if self.tier is ModelTier.FULL_ENSEMBLE else "degraded",
            version=__version__,
            device=detect_hardware().device,
            model_tier=self.tier,
            fallback_reason=self.fallback_reason,
        )
