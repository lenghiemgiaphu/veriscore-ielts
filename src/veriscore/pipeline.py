r"""End-to-end run: folds, features, learners, blend, intervals, metrics and the serving bundle.

What is out-of-fold, for a row :math:`i` in fold :math:`k`:

- the neural scores come from the checkpoint trained without fold :math:`k`;
- imputation, clipping, selection, ``lgb_cls_pred`` and every level-2 learner are fitted without
  fold :math:`k`;
- blend weights, learned rounding thresholds and conformal quantiles are fitted on rows outside
  fold :math:`k`.

Two indirect dependencies remain, as in standard stacking, because the rows outside fold :math:`k`
were themselves scored by models that saw fold :math:`k`: through the neural scores of the training
rows, and through the out-of-fold predictions behind the weights, thresholds and quantiles.
Removing them would need a complete cross-validation inside every fold. An untouched test set is
the only fully clean estimate.

Results are written to ``artifacts/experiments/<config name>/``: ``summary.json`` and, per track,
``metrics.json``, ``predictions.parquet``, ``importance.parquet`` and ``bundle.joblib``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from veriscore import __version__
from veriscore.api.schemas import ModelTier
from veriscore.calibration.conformal import CVPlusConformal, cross_conformal_intervals
from veriscore.calibration.ensemble import nested_blend
from veriscore.calibration.rounding import nested_round, round_half_up_band
from veriscore.config import FeatureConfig, ProjectConfig
from veriscore.data.ingest import Dataset
from veriscore.data.splits import Track, load_or_create_folds
from veriscore.evaluation.explain import calibration_table, fold_contributions, global_importance
from veriscore.evaluation.metrics import (
    coverage_by_band,
    interval_metrics,
    regression_metrics,
    threshold_ece,
)
from veriscore.evaluation.slices import slice_metrics
from veriscore.evaluation.stats import paired_bootstrap_ci, wilcoxon_test
from veriscore.features.build import build_features
from veriscore.features.text import tokens
from veriscore.models.losses import TARGETS
from veriscore.models.tabular import fit_oof, prepare_folds
from veriscore.models.tfidf_baseline import tfidf_ridge_oof
from veriscore.utils.hw import detect_hardware
from veriscore.utils.io import load_parquet, row_id_hash, save_json, save_parquet, sha256_file

logger = logging.getLogger(__name__)

# Below this many essays the numbers only show that the code runs.
SMALL_SAMPLE = 100
# Added to every scale, in bands. Models can agree and still be wrong: without it, one such row has
# a huge scaled residual and widens every interval. It is fixed in advance, never fitted.
BASE_SCALE = 0.25


@dataclass(frozen=True)
class Combined:
    """Candidate predictions for the blend and a per-row uncertainty scale."""

    names: list[str]
    matrix: np.ndarray  # (N, M)
    scales: np.ndarray  # (N,)


@dataclass(frozen=True)
class FoldScorer:
    fold: int
    preprocessor: Any
    models: dict[str, Any]
    weights: np.ndarray


@dataclass(frozen=True)
class ScoredRows:
    raw: np.ndarray  # (N,)
    rounded: np.ndarray  # (N,), half-up
    lower: np.ndarray
    upper: np.ndarray
    rubric: np.ndarray | None  # (N, 4) unrounded TR, CC, LR, GRA; None without a neural model


def feature_table(
    frame: pd.DataFrame, config: FeatureConfig, neural: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Features plus neural scores. The first neural run is the golden feature ``deberta_pred``."""
    runs = list(neural)
    x = build_features(frame, config, neural[runs[0]][:, 0] if runs else None)
    extra = {
        f"neural_{run}_{target}": neural[run][:, t]
        for run in runs
        for t, target in enumerate(TARGETS)
        if not (run == runs[0] and target == "overall") and not np.isnan(neural[run][:, t]).all()
    }
    return pd.concat([x, pd.DataFrame(extra, index=x.index)], axis=1) if extra else x


def combine(
    tabular: dict[str, np.ndarray], neural: dict[str, np.ndarray], quantiles: list[float]
) -> Combined:
    """Collect blend candidates.

    Quantile learners contribute the quantile closest to the median. A neural run contributes its
    direct overall band and, if it has all four criteria, their unrounded mean, so the blend
    decides between scoring the essay directly and averaging the rubric. The scale is ``BASE_SCALE``
    plus the spread between candidates plus the mean width of the quantile learners.
    """
    middle = int(np.argmin(np.abs(np.asarray(quantiles) - 0.5)))
    columns: dict[str, np.ndarray] = {}
    widths = []
    for name, values in tabular.items():
        if values.ndim == 2:
            columns[name] = values[:, middle]
            widths.append(values.max(axis=1) - values.min(axis=1))
        else:
            columns[name] = values
    for run, bands in neural.items():
        columns[f"neural:{run}"] = bands[:, 0]
        if not np.isnan(bands[:, 1:]).any():
            columns[f"neural:{run}:rubric"] = bands[:, 1:].mean(axis=1)
    matrix = np.column_stack(list(columns.values()))
    scales = BASE_SCALE + matrix.std(axis=1)
    if widths:
        scales = scales + np.mean(widths, axis=0)
    return Combined(list(columns), matrix, scales)


@dataclass(frozen=True)
class ScoringBundle:
    """Everything except the neural weights that is needed to score new essays."""

    name: str
    track: Track
    tier: ModelTier
    features: FeatureConfig
    quantiles: list[float]
    neural_runs: list[str]
    # Per run, in the order of ``folds``. The stack is only valid with these exact weights.
    checkpoint_hashes: dict[str, list[str | None]]
    folds: list[FoldScorer]
    conformal: CVPlusConformal
    band_reference: pd.DataFrame  # mean training features per band, for profile plots

    def score(
        self, frame: pd.DataFrame, neural: dict[str, list[np.ndarray]] | None = None
    ) -> ScoredRows:
        """Average of the fold models with a CV+ interval.

        ``neural[run][k]`` holds the (N, 5) bands of checkpoint ``k`` of that run. Stack ``k`` only
        ever sees checkpoint ``k``, exactly as for the out-of-fold rows it was evaluated on.
        """
        neural = neural or {}
        if list(neural) != self.neural_runs:
            raise ValueError(f"this bundle needs neural runs {self.neural_runs}")
        raw, scales = [], []
        for position, part in enumerate(self.folds):
            bands = {run: folds[position] for run, folds in neural.items()}
            x = part.preprocessor.transform(feature_table(frame, self.features, bands))
            tabular = {name: model.predict(x) for name, model in part.models.items()}
            combined = combine(tabular, bands, self.quantiles)
            raw.append(np.clip(combined.matrix @ part.weights, 1.0, 9.0))
            scales.append(combined.scales)
        fold_raw = np.column_stack(raw)
        intervals = self.conformal.predict(fold_raw, np.column_stack(scales))
        mean = fold_raw.mean(axis=1)
        rubric = None
        if neural:
            criteria = np.mean(neural[self.neural_runs[0]], axis=0)[:, 1:]
            rubric = None if np.isnan(criteria).any() else np.clip(criteria, 1.0, 9.0)
        return ScoredRows(
            raw=mean,
            rounded=round_half_up_band(mean),
            # The averaged score can fall just outside a CV+ interval; widening never hurts
            # coverage.
            lower=np.minimum(intervals.lower, mean),
            upper=np.maximum(intervals.upper, mean),
            rubric=rubric,
        )


def experiment_dir(artifacts_dir: Path, name: str) -> Path:
    return Path(artifacts_dir) / "experiments" / name


def _track_dir(artifacts_dir: Path, name: str, track: Track) -> Path:
    return experiment_dir(artifacts_dir, name) / f"track_{track.lower()}"


def _neural_oof(
    frame: pd.DataFrame, folds: pd.DataFrame, config: ProjectConfig, track: Track
) -> dict[str, Any]:
    """Neural results per run: loaded if ``ensemble.neural_runs`` is set, otherwise trained."""
    if not config.neural.enabled:
        return {}
    from veriscore.models.train_neural import load_oof, run_cv

    if not config.ensemble.neural_runs:
        hardware = detect_hardware(config.runtime.device, config.runtime.precision)
        if hardware.device == "cpu" and config.runtime.device == "auto":
            raise RuntimeError(
                f"no GPU found to train {config.neural.backbone}. Run on a GPU machine, set "
                "neural.enabled to false, or set runtime.device to cpu to train on the CPU anyway."
            )
        return {config.name: run_cv(frame, folds, config, track)}

    results = {}
    for run in config.ensemble.neural_runs:
        path = config.data.artifacts_dir / "neural" / run / f"track_{track.lower()}" / "oof.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Train that model first: "
                f"python scripts/run_pipeline.py --config configs/{run}.yaml"
            )
        oof = load_oof(path, ids=frame["id"].tolist())
        if oof.folds.tolist() != folds["fold"].tolist():
            raise ValueError(f"{path} was made with other folds")
        results[run] = oof
    return results


def _checkpoint_hash(config: ProjectConfig, run: str, track: Track, fold: int) -> str | None:
    from veriscore.models.train_neural import checkpoint_hash

    tracks = config.data.artifacts_dir / "neural" / run / f"track_{track.lower()}"
    return checkpoint_hash(tracks / f"fold_{fold}")


def _fold_mean(y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    return np.array([y[folds != fold].mean() for fold in folds])


def _sub_score_metrics(frame: pd.DataFrame, bands: np.ndarray) -> dict[str, Any]:
    """Metrics per criterion, on rows that have both a label and a prediction."""
    result = {}
    for t, target in enumerate(TARGETS[1:], start=1):
        truth = frame[target].to_numpy(dtype=float)
        seen = ~np.isnan(truth) & ~np.isnan(bands[:, t])
        if seen.any():
            predicted = bands[seen, t]
            result[target] = regression_metrics(
                truth[seen], predicted, round_half_up_band(predicted)
            )
    return result


def _compare(
    config: ProjectConfig, track: Track, predictions: pd.DataFrame
) -> dict[str, Any]:
    """Paired comparison with the saved reference run on identical rows and folds."""
    reference = config.evaluation.reference_model
    if reference == config.name:
        return {"reference": reference, "available": False, "reason": "this is the reference run"}
    path = _track_dir(config.data.artifacts_dir, reference, track) / "predictions.parquet"
    if not path.is_file():
        return {"reference": reference, "available": False, "reason": "no saved reference run"}
    other = load_parquet(path)
    if set(other["row_id_hash"]) != set(predictions["row_id_hash"]):
        return {"reference": reference, "available": False, "reason": "the rows differ"}
    other = other.set_index("id").loc[predictions["id"]].reset_index()
    if other["fold"].tolist() != predictions["fold"].tolist():
        return {"reference": reference, "available": False, "reason": "the folds differ"}
    result: dict[str, Any] = {"reference": reference, "available": True}
    for column in ("raw", "rounded"):
        ours = (predictions[column] - predictions["overall"]).abs().to_numpy()
        theirs = (other[column] - other["overall"]).abs().to_numpy()
        difference, lower, upper = paired_bootstrap_ci(
            ours,
            theirs,
            n_samples=config.evaluation.bootstrap_samples,
            seed=config.seed,
            groups=predictions["group"].to_numpy() if track == "B" else None,
        )
        result[f"mae_{column}"] = {
            "difference": difference,
            "ci_95": [lower, upper],
            "wilcoxon_p": wilcoxon_test(ours, theirs),
        }
    return result


def _records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-safe rows: NaN becomes null."""
    return json.loads(table.to_json(orient="records"))


def run_track(data: Dataset, config: ProjectConfig, track: Track) -> dict[str, Any]:
    """Run one track, write its artifacts and return the content of ``metrics.json``."""
    started = time.perf_counter()
    frame = data.frame.reset_index(drop=True)
    y = frame["overall"].to_numpy(dtype=float)
    folds = load_or_create_folds(
        frame,
        track,
        config.data.artifacts_dir,
        n_splits=config.cv.n_splits,
        seed=config.cv.seed,
        rare_class_min=config.data.rare_class_min,
        similarity_threshold=config.data.prompt_similarity_threshold,
    )
    fold_of = folds["fold"].to_numpy()

    neural_oof = _neural_oof(frame, folds, config, track)
    neural = {run: oof.predictions for run, oof in neural_oof.items()}
    tier = ModelTier.FULL_ENSEMBLE if neural else ModelTier.TABULAR_ONLY
    reason = None if neural else "neural.enabled is false in the config"

    x = feature_table(frame, config.features, neural)
    prepared = prepare_folds(x, y, folds, config, track)
    fitted = {name: fit_oof(name, prepared, y, config) for name in config.tabular.models}
    combined = combine(
        {name: result.predictions for name, result in fitted.items()},
        neural,
        config.tabular.quantiles,
    )
    blended, weights = nested_blend(
        combined.matrix, y, fold_of, seed=config.seed, objective=config.ensemble.objective
    )
    raw = np.clip(blended, 1.0, 9.0)
    rounded = {"half_up": round_half_up_band(raw)}
    if "opt_rounder" in config.ensemble.rounding:
        rounded["opt_rounder"] = nested_round(raw, y, fold_of)
    adaptive = config.conformal.locally_adaptive
    intervals = cross_conformal_intervals(
        raw, y, fold_of, combined.scales, config.conformal.alpha, adaptive
    )
    tfidf = tfidf_ridge_oof(frame, folds, config.seed)
    mean = _fold_mean(y, fold_of)

    predictions = pd.DataFrame(
        {
            "id": frame["id"],
            "fold": fold_of,
            "group": folds["group"],
            "task_type": frame["task_type"],
            "word_count": [len(tokens(essay)) for essay in frame["essay"]],
            "overall": y,
            "raw": raw,
            "rounded": rounded["half_up"],
            "lower": intervals.lower,
            "upper": intervals.upper,
            "scale": combined.scales,
            "tfidf_ridge": tfidf,
            "model_tier": tier.value,
            "row_id_hash": row_id_hash(frame["id"]),
            **{f"rounded_{name}": values for name, values in rounded.items()},
            **{f"base_{n}": combined.matrix[:, m] for m, n in enumerate(combined.names)},
        }
    )
    out = _track_dir(config.data.artifacts_dir, config.name, track)
    save_parquet(predictions, out / "predictions.parquet")

    fold_ids = np.unique(fold_of).tolist()
    bundle = ScoringBundle(
        name=config.name,
        track=track,
        tier=tier,
        features=config.features,
        quantiles=config.tabular.quantiles,
        neural_runs=list(neural),
        checkpoint_hashes={
            run: [_checkpoint_hash(config, run, track, part.fold) for part in prepared]
            for run in neural
        },
        folds=[
            FoldScorer(
                fold=part.fold,
                preprocessor=part.preprocessor,
                models={name: result.models[k] for name, result in fitted.items()},
                weights=weights[fold_ids.index(part.fold)],
            )
            for k, part in enumerate(prepared)
        ],
        conformal=CVPlusConformal(config.conformal.alpha, adaptive).fit(
            raw, y, fold_of, combined.scales
        ),
        band_reference=x.groupby(y).mean(),
    )
    # On held-out rows, so features that only help to memorise the training rows do not stand out.
    contributions = [
        fold_contributions(
            scorer.models, scorer.weights, combined.names, part.x_valid, config.tabular.quantiles
        )
        for scorer, part in zip(bundle.folds, prepared, strict=True)
    ]
    save_parquet(global_importance(contributions), out / "importance.parquet")
    bundle_path = out / "bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    report = {
        "name": config.name,
        "track": track,
        "model_tier": tier.value,
        "fallback_reason": reason,
        "n_rows": len(frame),
        "n_prompt_clusters": int(folds["group"].nunique()),
        "small_sample": len(frame) < SMALL_SAMPLE,
        "data_mode": data.mode,
        "duplicates_dropped": len(data.duplicates),
        "row_id_hash": row_id_hash(frame["id"]),
        "metrics": {name: regression_metrics(y, raw, values) for name, values in rounded.items()},
        "floors": {
            "fold_mean": regression_metrics(y, mean, round_half_up_band(mean)),
            "tfidf_ridge": regression_metrics(y, tfidf, round_half_up_band(tfidf)),
        },
        "base_models": {
            name: regression_metrics(y, values, round_half_up_band(values))
            for name, values in zip(combined.names, combined.matrix.T, strict=True)
        },
        "blend_weights": {
            name: weights[:, m].tolist() for m, name in enumerate(combined.names)
        },
        "neural": {
            run: {
                "ece": threshold_ece(
                    oof.probabilities[:, 0], y, n_bins=config.evaluation.ece_bins
                ),
                "reliability": _records(
                    calibration_table(oof.probabilities[:, 0], y, config.evaluation.ece_bins)
                ),
                "sub_scores": _sub_score_metrics(frame, oof.predictions),
            }
            for run, oof in neural_oof.items()
        },
        "intervals": {
            "nominal_coverage": 1 - config.conformal.alpha,
            **interval_metrics(y, intervals.lower, intervals.upper),
            "by_band": coverage_by_band(y, intervals.lower, intervals.upper),
        },
        "comparison": _compare(config, track, predictions),
        "importance_explained_weight": float(np.mean([c.explained_weight for c in contributions])),
        "slices": _records(slice_metrics(predictions)),
        "bundle_sha256": sha256_file(bundle_path),
        "config": config.model_dump(mode="json"),
        "version": __version__,
        "seconds": round(time.perf_counter() - started, 1),
    }
    save_json(report, out / "metrics.json")
    logger.info("track %s finished in %.1f s", track, report["seconds"])
    return report


def run_pipeline(data: Dataset, config: ProjectConfig) -> dict[str, Any]:
    """Run every configured track and write ``summary.json``."""
    reports = {track: run_track(data, config, track) for track in config.cv.tracks}
    first = next(iter(reports.values()))
    summary: dict[str, Any] = {
        "name": config.name,
        "model_tier": first["model_tier"],
        "fallback_reason": first["fallback_reason"],
        "n_rows": first["n_rows"],
        "small_sample": first["small_sample"],
        "tracks": {
            track: {
                **{key: r["metrics"]["half_up"][key] for key in r["metrics"]["half_up"]},
                "coverage": r["intervals"]["coverage"],
                "mean_width": r["intervals"]["mean_width"],
                "comparison": r["comparison"],
            }
            for track, r in reports.items()
        },
    }
    if {"A", "B"} <= reports.keys():
        # Positive: the model does worse on prompts it has not seen.
        summary["prompt_gap_mae"] = (
            reports["B"]["metrics"]["half_up"]["mae_raw"]
            - reports["A"]["metrics"]["half_up"]["mae_raw"]
        )
    save_json(summary, experiment_dir(config.data.artifacts_dir, config.name) / "summary.json")
    return summary


class BundleError(RuntimeError):
    """A saved bundle is missing or does not match its recorded hash."""


def load_bundle(artifacts_dir: Path, name: str, track: Track) -> ScoringBundle:
    """Load a bundle after checking it against ``metrics.json``.

    joblib files can run code when loaded, so only bundles written by this project are accepted.
    The hash catches damaged or swapped files, not an attacker who can edit both.
    """
    path = _track_dir(artifacts_dir, name, track) / "bundle.joblib"
    record = path.with_name("metrics.json")
    if not path.is_file() or not record.is_file():
        raise BundleError(f"no finished run at {path.parent}")
    expected = json.loads(record.read_text(encoding="utf-8"))["bundle_sha256"]
    if sha256_file(path) != expected:
        raise BundleError(f"{path} does not match the SHA-256 in {record.name}")
    return joblib.load(path)
