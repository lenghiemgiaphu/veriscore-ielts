"""Fill the marked result tables in README.md and docs/ from saved runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from veriscore.config import load_config
from veriscore.evaluation.report import update_docs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--root", type=Path, default=Path("."), help="folder with README.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    artifacts_dir = load_config(args.config).data.artifacts_dir
    changed = [
        path
        for folder in (args.root, args.root / "docs")
        for path in update_docs(artifacts_dir, folder)
    ]
    print("\n".join(f"Updated {path}" for path in changed) or "Nothing to update")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
