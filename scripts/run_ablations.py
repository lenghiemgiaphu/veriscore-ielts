"""Ablations: change one component of a base config at a time, on identical rows and folds.

Tabular variants reuse the base run's neural scores. Neural variants train the transformer again
for every fold, so they need a GPU and several times the training time of the base run.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from veriscore.calibration.rounding import nested_round
from veriscore.config import ProjectConfig, load_config
from veriscore.data.ingest import Dataset, load_dataset
from veriscore.evaluation.metrics import quadratic_weighted_kappa
from veriscore.evaluation.report import ABLATION_NOTE, ablation_rows
from veriscore.evaluation.stats import paired_bootstrap_ci, wilcoxon_test
from veriscore.pipeline import experiment_dir, run_pipeline
from veriscore.utils.io import load_parquet, save_json, save_text
from veriscore.utils.seed import seed_everything

logger = logging.getLogger("ablations")


@dataclass(frozen=True)
class Variant:
    name: str
    group: str
    change: str
    apply: Callable[[ProjectConfig], None]


def _set(section: str, **values: Any) -> Callable[[ProjectConfig], None]:
    def apply(config: ProjectConfig) -> None:
        for key, value in values.items():
            setattr(getattr(config, section), key, value)

    return apply


def _drop_quantile_learners(config: ProjectConfig) -> None:
    kept = [name for name in config.tabular.models if not name.endswith("_quantile")]
    config.tabular.models = kept or config.tabular.models


VARIANTS: tuple[Variant, ...] = (
    Variant("legacy_only", "tabular", "Surface features only",
            _set("features", linguistic=False, factual=False)),
    Variant("no_linguistic", "tabular", "No linguistic features",
            _set("features", linguistic=False)),
    Variant("no_factual", "tabular", "No factual features", _set("features", factual=False)),
    Variant("legacy_interactions", "tabular", "Unguarded interaction ratios",
            _set("features", interactions="legacy")),
    Variant("no_quantile_learners", "tabular", "No quantile learners", _drop_quantile_learners),
    Variant("mae_qwk_objective", "tabular", "Blend weights fitted on MAE + (1 - QWK)",
            _set("ensemble", objective="mae_qwk")),
    Variant("coral_head", "neural", "CORAL head", _set("neural", head="coral")),
    Variant("corn_head", "neural", "CORN head", _set("neural", head="corn")),
    Variant("no_awp", "neural", "No adversarial weight perturbation", _set("awp", enabled=False)),
    Variant("no_monotonicity", "neural", "No monotonicity penalty",
            _set("losses", monotonicity_weight=0.0)),
    Variant("no_coupling", "neural", "No rubric coupling", _set("losses", coupling_weight=0.0)),
    Variant("attention_pooling", "neural", "Attention pooling only",
            _set("neural", pooling=["attention"])),
    Variant("uncertainty_weighting", "neural", "Learned task weights",
            _set("losses", uncertainty_weighting=True)),
)
# Rounding does not change any model, so it is evaluated on the base run's saved scores.
ROUNDING = Variant("opt_rounder", "tabular", "Learned rounding thresholds", lambda config: None)


def build_variants(base: ProjectConfig, group: str) -> list[tuple[Variant, ProjectConfig]]:
    """Configs that differ from ``base`` in one component.

    Variants equal to the base or to an earlier variant are left out.

    Neural variants exist only if the base config trains its own model.
    """
    trains = base.neural.enabled and not base.ensemble.neural_runs
    result: list[tuple[Variant, ProjectConfig]] = []
    seen = [base]
    for variant in VARIANTS:
        if group not in ("all", variant.group) or (variant.group == "neural" and not trains):
            continue
        config = base.model_copy(deep=True)
        variant.apply(config)
        # Assignment is not validated, so check the changed config as a whole.
        config = ProjectConfig.model_validate(config.model_dump())
        if config in seen:
            continue
        seen.append(config.model_copy(deep=True))
        config.name = f"{base.name}__{variant.name}"
        config.evaluation.reference_model = base.name
        if variant.group == "tabular" and trains:
            config.ensemble.neural_runs = [base.name]
        result.append((variant, config))
    return result


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    steps = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(steps, 1.0)
    return adjusted.tolist()


def _metrics(config: ProjectConfig, name: str, track: str) -> dict[str, Any]:
    path = experiment_dir(config.data.artifacts_dir, name) / f"track_{track.lower()}"
    return json.loads((path / "metrics.json").read_text(encoding="utf-8"))


def _delta(after: float | None, before: float | None) -> float | None:
    return None if after is None or before is None else after - before


def _model_result(base: ProjectConfig, config: ProjectConfig, track: str) -> dict[str, Any]:
    ours, reference = (_metrics(base, name, track) for name in (config.name, base.name))
    comparison = ours["comparison"]
    if not comparison["available"]:
        raise RuntimeError(f"{config.name} cannot be compared: {comparison['reason']}")
    test = comparison["mae_raw"]
    after, before = ours["metrics"]["half_up"], reference["metrics"]["half_up"]
    return {
        "metric": "mae_raw",
        "delta_mae": test["difference"],
        "ci_95": test["ci_95"],
        "wilcoxon_p": test["wilcoxon_p"],
        "delta_qwk": _delta(after["qwk"], before["qwk"]),
        "mae_raw": after["mae_raw"],
        "qwk": after["qwk"],
    }


def _rounding_result(base: ProjectConfig, track: str) -> dict[str, Any]:
    folder = experiment_dir(base.data.artifacts_dir, base.name) / f"track_{track.lower()}"
    rows = load_parquet(folder / "predictions.parquet")
    y, raw = rows["overall"].to_numpy(), rows["raw"].to_numpy()
    learned = nested_round(raw, y, rows["fold"].to_numpy())
    half_up = rows["rounded_half_up"].to_numpy()
    ours, reference = np.abs(learned - y), np.abs(half_up - y)
    difference, lower, upper = paired_bootstrap_ci(
        ours,
        reference,
        n_samples=base.evaluation.bootstrap_samples,
        seed=base.seed,
        groups=rows["group"].to_numpy() if track == "B" else None,
    )
    qwk = quadratic_weighted_kappa(y, learned)
    return {
        "metric": "mae_rounded",
        "delta_mae": difference,
        "ci_95": [lower, upper],
        "wilcoxon_p": wilcoxon_test(ours, reference),
        "delta_qwk": _delta(qwk, quadratic_weighted_kappa(y, half_up)),
        "mae_raw": float(np.abs(raw - y).mean()),
        "qwk": qwk,
    }


def _earlier_variants(path: Path, identity: dict[str, Any]) -> list[dict[str, Any]]:
    """Saved variants of the same base result, so that the two groups can run separately."""
    if not path.is_file():
        return []
    saved = json.loads(path.read_text(encoding="utf-8"))
    if any(saved.get(key) != value for key, value in identity.items()):
        logger.warning("%s belongs to another version of the base run; starting over", path)
        return []
    return saved["variants"]


def run_study(data: Dataset, base: ProjectConfig, group: str) -> dict[str, Any]:
    """Run the base config and every variant, then write the JSON and Markdown reports."""
    variants = build_variants(base, group)
    with_rounding = group in ("tabular", "all")
    if not variants and not with_rounding:
        raise ValueError(
            f"{base.name} has no neural variants: it does not train a model of its own"
        )
    tracks = list(base.cv.tracks)
    logger.info("base run: %s", base.name)
    run_pipeline(data, base)
    reports = {track: _metrics(base, base.name, track) for track in tracks}
    first = reports[tracks[0]]
    identity = {
        "base": base.name,
        "n_rows": first["n_rows"],
        "row_id_hash": first["row_id_hash"],
        "version": first["version"],
        "base_metrics": {track: r["metrics"]["half_up"] for track, r in reports.items()},
    }

    entries = []
    for number, (variant, config) in enumerate(variants, start=1):
        logger.info("variant %d of %d: %s", number, len(variants), config.name)
        run_pipeline(data, config)
        results = {track: _model_result(base, config, track) for track in tracks}
        entries.append((variant, results))
    if with_rounding:
        entries.append((ROUNDING, {track: _rounding_result(base, track) for track in tracks}))

    folder = Path(base.data.artifacts_dir) / "ablations"
    path = folder / f"{base.name}.json"
    fresh = [
        {"name": v.name, "group": v.group, "change": v.change, "tracks": results}
        for v, results in entries
    ]
    names = {entry["name"] for entry in fresh}
    kept = [entry for entry in _earlier_variants(path, identity) if entry["name"] not in names]
    study = {**identity, "small_sample": first["small_sample"], "variants": [*kept, *fresh]}
    results = [result for entry in study["variants"] for result in entry["tracks"].values()]
    for result, p in zip(results, holm([r["wilcoxon_p"] for r in results]), strict=True):
        result["holm_p"] = p
    save_json(study, path)
    save_text(format_report(study), folder / "ABLATION_REPORT.md")
    return study


def format_report(study: dict[str, Any]) -> str:
    lines = [f"# Ablations of `{study['base']}`", ""]
    if study["small_sample"]:
        lines += [
            f"**Code check on {study['n_rows']} essays, not a result.** "
            "Too few essays for these numbers to say anything about model quality.",
            "",
        ]
    lines += [
        f"{study['n_rows']} essays, rows `{study['row_id_hash'][:12]}`, "
        f"version {study['version']}.",
        "",
        ablation_rows(study),
        "",
        ABLATION_NOTE,
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--data", type=Path, nargs="+",
        help="input CSV; several files are concatenated (default: data.csv_path in the config)",
    )
    parser.add_argument("--group", choices=("tabular", "neural", "all"), default="tabular")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    seed_everything(config.seed)
    data = load_dataset(
        args.data or config.data.csv_path,
        near_duplicate_threshold=config.data.near_duplicate_threshold,
        rubric_min_coverage=config.data.rubric_min_coverage,
    )
    try:
        study = run_study(data, config, args.group)
    except ValueError as error:
        if "no neural variants" not in str(error):
            raise
        print(error)
        return 1
    folder = Path(config.data.artifacts_dir) / "ablations"
    print(f"{len(study['variants'])} variants compared with {config.name}.")
    if study["small_sample"]:
        print("Too few essays for these numbers to say anything about model quality.")
    print(f"Written to {folder / 'ABLATION_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
