"""Turn saved run artifacts into report tables. Missing values render as TBD.

Every number comes from ``experiments/<run>/track_<a|b>/metrics.json`` or
``ablations/<base>.json``. Runs on too few essays are named, but their numbers are not shown.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from veriscore.utils.io import save_text

TBD = "TBD (awaiting GPU run)"
EXPECTED_RUNS: dict[str, str] = {
    "baseline_v1": "baseline_v1",
    "v2_deberta_multitask": "DeBERTa-v3 multi-task",
    "v2_modernbert": "ModernBERT multi-task",
    "ensemble_stack": "Full stack",
}
FLOOR = "TF-IDF + Ridge (floor)"
_TRACKS = {"A": "A (in-prompt)", "B": "B (cross-prompt)"}
_RESULT_COLUMNS = (
    "Model", "Track", "MAE", "MAE rounded", "RMSE", "QWK", "Within ±0.5", "Coverage",
    "ΔMAE vs reference [95% CI]",
)


def load_runs(artifacts_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """``{run name: {track: metrics.json}}`` for every finished run."""
    runs: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted((Path(artifacts_dir) / "experiments").glob("*/track_*/metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault(report["name"], {})[report["track"]] = report
    return runs


def _number(value: float | None, pattern: str = "{:.4f}") -> str:
    return "n/a" if value is None else pattern.format(value)


def format_delta(delta: float | None, interval: list[float] | None) -> str:
    if delta is None:
        return "n/a"
    if interval is None:
        return f"{delta:+.4f}"
    return f"{delta:+.4f} [{interval[0]:+.4f}, {interval[1]:+.4f}]"


def _table(columns: tuple[str, ...], rows: list[list[str]]) -> str:
    lines = [columns, ["---"] * len(columns), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _metric_cells(metrics: dict[str, Any]) -> list[str]:
    return [
        _number(metrics["mae_raw"]),
        _number(metrics["mae_rounded"]),
        _number(metrics["rmse"]),
        _number(metrics["qwk"]),
        _number(metrics["within_half_acc"], "{:.1%}"),
    ]


def _comparison_cell(report: dict[str, Any]) -> str:
    comparison = report["comparison"]
    if report["name"] == comparison["reference"]:
        return "reference"
    if not comparison["available"]:
        return f"n/a ({comparison['reason']})"
    result = comparison["mae_raw"]
    return format_delta(result["difference"], result["ci_95"])


def _provenance(reports: list[dict[str, Any]]) -> str:
    sources = sorted({(r["n_rows"], r["row_id_hash"][:12], r["version"]) for r in reports})
    text = "; ".join(f"{n} essays, rows `{digest}`, version {v}" for n, digest, v in sources)
    line = f"Source: {text}. Cross-validated, half-up rounding."
    if len({digest for _, digest, _ in sources}) > 1:
        line += " **The runs used different rows, so their lines are not directly comparable.**"
    return line


def build_results_table(artifacts_dir: Path) -> str:
    """Markdown results per run and track. Expected runs that are missing are TBD."""
    runs = {name: tracks for name, tracks in load_runs(artifacts_dir).items() if "__" not in name}
    small = sorted(name for name, t in runs.items() if any(r["small_sample"] for r in t.values()))
    real = {name: tracks for name, tracks in runs.items() if name not in small}
    labels = EXPECTED_RUNS | {name: name for name in real if name not in EXPECTED_RUNS}
    shown = [report for name in labels for report in real.get(name, {}).values()]

    rows = []
    for track, track_label in _TRACKS.items():
        # The floor does not depend on the config, only on rows and folds.
        source = next((r for r in shown if r["track"] == track), None)
        empty = [TBD] * (len(_RESULT_COLUMNS) - 2)
        floor = _metric_cells(source["floors"]["tfidf_ridge"]) + ["n/a"] * 2 if source else empty
        rows.append([FLOOR, track_label, *floor])
        for name, label in labels.items():
            report = real.get(name, {}).get(track)
            cells = empty
            if report:
                cells = [
                    *_metric_cells(report["metrics"]["half_up"]),
                    _number(report["intervals"]["coverage"], "{:.1%}"),
                    _comparison_cell(report),
                ]
                if report["fallback_reason"]:
                    label = f"{label} (`{report['model_tier']}`)"
            rows.append([label, track_label, *cells])

    parts = [_table(_RESULT_COLUMNS, rows)]
    if shown:
        nominal = sorted({r["intervals"]["nominal_coverage"] for r in shown})
        parts.append(
            _provenance(shown)
            + " Nominal interval coverage: "
            + ", ".join(f"{value:.0%}" for value in nominal)
            + ". A negative ΔMAE is better than the reference."
        )
    if small:
        names = ", ".join(f"`{name}`" for name in small)
        parts.append(f"Code check only, too few essays to report numbers: {names}.")
    return "\n\n".join(parts)


# --- Ablations ---------------------------------------------------------------------------------

_ABLATION_COLUMNS = (
    "Change", "Track", "Tested on", "ΔMAE [95% CI]", "ΔQWK", "Wilcoxon p", "Holm p",
)


def load_ablations(artifacts_dir: Path) -> list[dict[str, Any]]:
    paths = sorted((Path(artifacts_dir) / "ablations").glob("*.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def ablation_rows(study: dict[str, Any]) -> str:
    """The Markdown table of one study, whatever its size."""
    rows = [
        [
            variant["change"],
            track,
            "rounded band" if result["metric"] == "mae_rounded" else "raw score",
            format_delta(result["delta_mae"], result["ci_95"]),
            _number(result["delta_qwk"], "{:+.4f}"),
            _number(result["wilcoxon_p"], "{:.3g}"),
            _number(result["holm_p"], "{:.3g}"),
        ]
        for variant in study["variants"]
        for track, result in variant["tracks"].items()
    ]
    return _table(_ABLATION_COLUMNS, rows)


ABLATION_NOTE = (
    "Differences are variant minus base, so a positive ΔMAE means the change made the model worse. "
    "Intervals are paired bootstraps, by prompt cluster on Track B, and are not adjusted for "
    "multiple comparisons. Wilcoxon p-values treat essays as independent; Holm adjusts them over "
    "every row of the table."
)


def build_ablation_table(artifacts_dir: Path) -> str:
    studies = load_ablations(artifacts_dir)
    parts = []
    for study in studies:
        if study["small_sample"]:
            continue
        parts.append(f"**Base: `{study['base']}`**\n\n{ablation_rows(study)}\n\n"
                     f"{_provenance([study])}")
    if parts:
        parts.append(ABLATION_NOTE)
    else:
        parts.append(TBD)
    small = [f"`{study['base']}`" for study in studies if study["small_sample"]]
    if small:
        parts.append(f"Code check only, too few essays to report numbers: {', '.join(small)}.")
    return "\n\n".join(parts)


# --- Documents ---------------------------------------------------------------------------------


def _replace_block(text: str, name: str, content: str) -> str:
    start, end = f"<!-- veriscore:{name}:start -->", f"<!-- veriscore:{name}:end -->"
    if text.count(start) != text.count(end):
        raise ValueError(f"unbalanced '{name}' markers")
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    return pattern.sub(lambda _: f"{start}\n{content}\n{end}", text)


def update_docs(artifacts_dir: Path, docs_dir: Path) -> list[Path]:
    """Refresh the marked blocks in ``docs_dir/*.md`` and return the files that changed."""
    blocks = {
        "results": build_results_table(artifacts_dir),
        "ablations": build_ablation_table(artifacts_dir),
    }
    changed = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        if path.name == "CLAUDE_CODE_HANDOFF.md":
            continue
        before = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
        after = before
        try:
            for name, content in blocks.items():
                after = _replace_block(after, name, content)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
        if after != before:
            save_text(after, path)
            changed.append(path)
    return changed
