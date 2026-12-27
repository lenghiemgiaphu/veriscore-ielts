"""Data quality and integrity audit.

The audit runs on frames that may break the data contract, so it reports bad rows instead of
stopping at them. Reports hold row IDs and statistics only, never essay text.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from veriscore.calibration.rounding import round_half_up_band
from veriscore.data.ingest import (
    RUBRIC_COLUMNS,
    SMALL_SAMPLE,
    PreparedData,
    detect_mode,
    find_duplicates,
)
from veriscore.data.splits import cluster_prompts
from veriscore.features.factual import ground

# IELTS asks for at least 150 words in Task 1 and 250 in Task 2.
MIN_WORDS = {"task1": 150, "task2": 250}
# With one or two figures in an essay, a precision below the floor says very little.
MIN_FIGURES = 3
_ALL_BANDS = np.arange(1.0, 9.5, 0.5)


def numeric_discrepancies(frame: pd.DataFrame, precision_floor: float = 0.5) -> dict[str, Any]:
    r"""Compare figures in each essay with those in its image description.

    Precision is taken over distinct (kind, value) pairs, years excluded because nearly every
    essay repeats them from the prompt. A row is flagged when it has at least ``MIN_FIGURES``
    figures and precision is below the floor. Derived figures ("5% lower") count as unsupported,
    so a flag is a request for manual review, not proof of an error.
    """
    rows = []
    for row in frame[frame["image_description"] != ""].itertuples():
        result = ground(row.essay, row.image_description)
        supported = {(m.kind, m.value) for m, ok in result.mentions if ok}
        essay = {(m.kind, m.value): m for m, _ in result.mentions}
        unsupported = [m for key, m in essay.items() if key not in supported]
        figures = sum(kind != "year" for kind, _ in essay)
        wrong = sum(m.kind != "year" for m in unsupported)
        precision = (figures - wrong) / figures if figures else None
        rows.append(
            {
                "id": row.id,
                "figures": figures,
                "precision": None if precision is None else round(precision, 4),
                "unsupported": sorted({m.text.strip() for m in unsupported}),
                "not_mentioned": sorted({m.text.strip() for m in result.missing}),
                "flagged": bool(
                    result.recall is not None
                    and figures >= MIN_FIGURES
                    and precision < precision_floor
                ),
            }
        )
    return {
        "precision_floor": precision_floor,
        "rows_checked": len(rows),
        "flagged_ids": [r["id"] for r in rows if r["flagged"]],
        "rows": rows,
    }


def rounding_check(frame: pd.DataFrame) -> dict[str, Any]:
    """Test which rounding rule reproduces ``overall`` from the mean of the four sub-scores.

    Only means ending in .25 separate half-up from ties-to-even (6.25 gives 6.5 or 6.0). Both
    send .75 up, so without .25 means the data cannot tell the two rules apart.
    """
    rows = frame[frame[["overall", *RUBRIC_COLUMNS]].notna().all(axis=1)]
    mean = rows[list(RUBRIC_COLUMNS)].mean(axis=1).to_numpy(dtype=float)
    overall = rows["overall"].to_numpy(dtype=float)
    half_up = round_half_up_band(mean)
    rules = {
        "half_up": half_up,
        "half_even": np.round(2 * mean) / 2,
        "half_down": np.ceil(2 * mean - 0.5) / 2,
    }
    wrong = half_up != overall
    return {
        "rows_checked": len(rows),
        "agreement": {name: int((value == overall).sum()) for name, value in rules.items()},
        "ties_at_25": int(np.isclose(mean % 1, 0.25).sum()),
        "ties_at_75": int(np.isclose(mean % 1, 0.75).sum()),
        "half_up_mismatches": [
            {"id": i, "overall": o, "expected": e}
            for i, o, e in zip(rows["id"][wrong], overall[wrong], half_up[wrong], strict=True)
        ],
    }


def _length_stats(frame: pd.DataFrame) -> dict[str, Any]:
    words = frame["essay"].str.split().str.len()
    q1, median, q3 = words.quantile([0.25, 0.5, 0.75])
    outlier = (words < q1 - 3 * (q3 - q1)) | (words > q3 + 3 * (q3 - q1))
    short = words < frame["task_type"].map(MIN_WORDS)
    return {
        "min": int(words.min()),
        "median": float(median),
        "mean": round(float(words.mean()), 2),
        "max": int(words.max()),
        "below_task_minimum_ids": frame.loc[short, "id"].tolist(),
        "outlier_ids": frame.loc[outlier, "id"].tolist(),
    }


def audit_dataset(
    data: PreparedData,
    *,
    near_duplicate_threshold: float = 0.85,
    prompt_similarity_threshold: float = 0.9,
    rare_class_min: int = 5,
    rubric_min_coverage: float = 0.5,
    numeric_precision_floor: float = 0.5,
    n_splits: int = 5,
) -> dict[str, Any]:
    """JSON-serializable report. ``status`` is "fail" if ``load_dataset`` would reject the data."""
    frame = data.frame
    counts = frame["overall"].value_counts()
    duplicates = find_duplicates(frame, near_duplicate_threshold)
    sizes = np.bincount(cluster_prompts(frame["prompt"], prompt_similarity_threshold))
    corrupt = frame[["prompt", "image_description", "essay"]].apply(
        lambda column: column.str.contains("\ufffd", regex=False)
    )
    return {
        "status": "fail" if data.issues else "pass",
        "n_rows": len(frame),
        "n_rows_after_dedup": len(frame) - len(duplicates),
        "small_sample": len(frame) - len(duplicates) < SMALL_SAMPLE,
        "mode": detect_mode(frame, rubric_min_coverage),
        "ignored_columns": data.ignored_columns,
        "invalid_values": [asdict(issue) for issue in data.issues],
        "replacement_character_ids": {
            name: frame.loc[corrupt[name], "id"].tolist()
            for name in corrupt
            if corrupt[name].any()
        },
        "task_counts": {k: int(v) for k, v in frame["task_type"].value_counts().items()},
        "bands": {
            "counts": {str(b): int(counts.get(b, 0)) for b in _ALL_BANDS if b in counts},
            "rare": [float(b) for b in _ALL_BANDS if 0 < counts.get(b, 0) < rare_class_min],
            "absent": [float(b) for b in _ALL_BANDS if b not in counts],
        },
        "essay_words": _length_stats(frame),
        "missing_sub_scores": {name: int(frame[name].isna().sum()) for name in RUBRIC_COLUMNS},
        "duplicates": {
            "threshold": near_duplicate_threshold,
            "exact": sum(pair.kind == "exact" for pair in duplicates),
            "near": sum(pair.kind == "near" for pair in duplicates),
            "label_conflicts": sum(pair.label_conflict for pair in duplicates),
            "pairs": [asdict(pair) for pair in duplicates],
        },
        "prompt_clusters": {
            "count": len(sizes),
            "largest": int(sizes.max()),
            "singletons": int((sizes == 1).sum()),
            "track_b_feasible": len(sizes) >= n_splits,
        },
        "rounding": rounding_check(frame),
        "task1_numeric": numeric_discrepancies(frame, numeric_precision_floor),
    }


def _ids(values: list[str], limit: int = 20) -> str:
    if not values:
        return "none"
    shown = ", ".join(f"`{value}`" for value in values[:limit])
    return shown + (f" and {len(values) - limit} more" if len(values) > limit else "")


def render_markdown(report: dict[str, Any]) -> str:
    """Human-readable summary of :func:`audit_dataset`."""
    words, dup, rounding = report["essay_words"], report["duplicates"], report["rounding"]
    numeric, clusters = report["task1_numeric"], report["prompt_clusters"]
    agreement, checked = rounding["agreement"], rounding["rows_checked"]
    corrupt = sorted({i for ids in report["replacement_character_ids"].values() for i in ids})
    lines = [
        "# Data audit",
        "",
        f"**Status: {report['status'].upper()}**",
        "",
        *(
            [
                f"**Too few essays to train on: {report['n_rows_after_dedup']}.** The format is "
                f"checked, but results on fewer than {SMALL_SAMPLE} essays are never reported.",
                "",
            ]
            if report["small_sample"]
            else []
        ),
        "| Check | Result |",
        "|---|---|",
        f"| Rows (after deduplication) | {report['n_rows']} ({report['n_rows_after_dedup']}) |",
        f"| Mode | {report['mode']} |",
        f"| Tasks | {report['task_counts']} |",
        f"| Invalid values | {len(report['invalid_values'])} |",
        f"| Essay words (min / median / max) | {words['min']} / {words['median']:g} / "
        f"{words['max']} |",
        f"| Below the task's minimum length | {_ids(words['below_task_minimum_ids'])} |",
        f"| Length outliers | {_ids(words['outlier_ids'])} |",
        f"| Text with U+FFFD (lost characters) | {_ids(corrupt)} |",
        f"| Exact / near duplicates | {dup['exact']} / {dup['near']} |",
        f"| Duplicates with conflicting labels | {dup['label_conflicts']} |",
        f"| Prompt clusters (largest) | {clusters['count']} ({clusters['largest']}) |",
        f"| Enough clusters for Track B | {'yes' if clusters['track_b_feasible'] else 'no'} |",
        "",
        "## Bands",
        "",
        "| Band | Rows |",
        "|---|---|",
        *(f"| {band} | {count} |" for band, count in report["bands"]["counts"].items()),
        "",
        "## Rounding of the four sub-scores",
        "",
        "| Rule | Rows reproduced |",
        "|---|---|",
        *(f"| {name} | {count} / {checked} |" for name, count in agreement.items()),
        "",
        f"Means ending in .25: {rounding['ties_at_25']}; in .75: {rounding['ties_at_75']}.",
    ]
    if checked and agreement["half_up"] == agreement["half_even"] and not rounding["ties_at_25"]:
        lines.append("No .25 means, so this data cannot separate half-up from ties-to-even.")
    lines += [
        "",
        "## Task 1 figures missing from the image description",
        "",
        f"Flagged for manual review: {_ids(numeric['flagged_ids'])}",
        "",
    ]
    listed = [r for r in numeric["rows"] if r["flagged"]][:50]
    if listed:
        lines += ["| ID | Precision | Unsupported figures |", "|---|---|---|"]
        lines += [
            f"| `{r['id']}` | {r['precision']:.2f} | {', '.join(r['unsupported'])} |"
            for r in listed
        ]
        lines.append("")
    if report["invalid_values"]:
        lines += ["## Invalid values", "", "| Row | ID | Column | Problem |", "|---|---|---|---|"]
        lines += [
            f"| {i['row']} | `{i['id']}` | {i['column']} | {i['code']} |"
            for i in report["invalid_values"][:50]
        ]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
