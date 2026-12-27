"""Turn saved run artifacts into report tables. Missing values render as TBD."""

from __future__ import annotations

from pathlib import Path

TBD = "TBD (awaiting GPU run)"


def build_results_table(artifacts_dir: Path) -> str:
    raise NotImplementedError("TODO(Phase 5): Markdown table from metrics JSON only")


def update_docs(artifacts_dir: Path, docs_dir: Path) -> None:
    raise NotImplementedError("TODO(Phase 5): replace marked table blocks, keep provenance")
