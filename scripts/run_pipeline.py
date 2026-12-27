"""End-to-end training and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    parse_args(argv)
    raise NotImplementedError(
        "TODO(Phase 4): ingest, folds, features, models, stack, blend, conformal, metrics"
    )


if __name__ == "__main__":
    main()
