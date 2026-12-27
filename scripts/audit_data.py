"""Audit the input CSV and write data_audit.json and data_audit.md to the artifacts folder.

Exits with status 1 if the data breaks the input contract.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from veriscore.config import load_config
from veriscore.data.audit import audit_dataset, render_markdown
from veriscore.data.ingest import prepare_frame, read_csv
from veriscore.utils.io import save_json, save_text, sha256_file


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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    paths = args.data or [config.data.csv_path]
    data = prepare_frame(read_csv(paths))
    report = {
        "source": [{"file": p.name, "sha256": sha256_file(p)} for p in paths],
        **audit_dataset(
            data,
            near_duplicate_threshold=config.data.near_duplicate_threshold,
            prompt_similarity_threshold=config.data.prompt_similarity_threshold,
            rare_class_min=config.data.rare_class_min,
            rubric_min_coverage=config.data.rubric_min_coverage,
            numeric_precision_floor=config.data.numeric_precision_floor,
            n_splits=config.cv.n_splits,
        ),
    }
    summary = render_markdown(report)
    save_json(report, config.data.artifacts_dir / "data_audit.json")
    save_text(summary, config.data.artifacts_dir / "data_audit.md")
    print(summary)
    print(f"Written to {config.data.artifacts_dir / 'data_audit.json'}")
    return 1 if data.issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
