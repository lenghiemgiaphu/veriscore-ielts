"""End-to-end training and evaluation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from veriscore.config import load_config
from veriscore.data.ingest import load_dataset
from veriscore.pipeline import experiment_dir, run_pipeline
from veriscore.utils.seed import seed_everything


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        help="input CSV; several files are concatenated (default: data.csv_path in the config)",
    )
    return parser.parse_args(argv)


def _cell(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def format_summary(summary: dict[str, Any]) -> str:
    keys = ("mae_raw", "mae_rounded", "rmse", "qwk", "within_half_acc", "coverage", "mean_width")
    lines = [
        f"{summary['name']} | tier: {summary['model_tier']} | rows: {summary['n_rows']}",
        "track  " + "  ".join(f"{key:>15}" for key in keys),
    ]
    for track, row in summary["tracks"].items():
        lines.append(f"{track:<5}  " + "  ".join(f"{_cell(row[key]):>15}" for key in keys))
    if summary["fallback_reason"]:
        lines.append(f"Fallback: {summary['fallback_reason']}")
    if summary["small_sample"]:
        lines.append("Too few essays for these numbers to say anything about model quality.")
    return "\n".join(lines)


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
    summary = run_pipeline(data, config)
    print(format_summary(summary))
    print(f"Written to {experiment_dir(config.data.artifacts_dir, config.name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
