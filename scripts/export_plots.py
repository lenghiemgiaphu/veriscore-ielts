"""Export figures (PNG and SVG) from saved results. Nothing is computed from a model here."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from veriscore.config import load_config  # noqa: E402
from veriscore.pipeline import experiment_dir  # noqa: E402
from veriscore.utils.io import load_parquet  # noqa: E402

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
BLUE = "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
TRACK_NAMES = {"A": "Track A (in-prompt)", "B": "Track B (cross-prompt)"}
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.bottom": False,
    "ytick.left": False, "font.size": 9.5, "svg.hashsalt": "veriscore",
}
REFERENCE = {"color": MUTED, "linewidth": 1.5, "linestyle": (0, (6, 4)), "zorder": 1}


def _note(figure: Figure, n_rows: int, small: bool) -> None:
    """Label figures from runs that are too small to mean anything, inside the image itself."""
    if small:
        figure.suptitle(
            f"Code check on {n_rows} essays, not a result", x=0.01, ha="left", fontsize=11,
            fontweight="bold", color=INK,
        )


def residuals_by_band(ax: Axes, rows: pd.DataFrame, report: dict[str, Any]) -> None:
    error = rows["raw"] - rows["overall"]
    bands = sorted(rows["overall"].unique())
    groups = [error[rows["overall"] == band].to_numpy() for band in bands]
    ax.axhline(0, **REFERENCE)
    for position, values in enumerate(groups):
        if len(values) >= 10:
            ax.boxplot(
                values, positions=[position], widths=0.4, patch_artist=True, showfliers=False,
                boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE},
                medianprops={"color": BLUE, "linewidth": 2},
                whiskerprops={"color": BLUE}, capprops={"color": BLUE},
            )
        else:  # a box would hide how few essays there are
            ax.scatter([position] * len(values), values, s=48, color=BLUE, edgecolor=SURFACE,
                       linewidth=1.5, zorder=3)
    ax.set_xticks(range(len(bands)), [f"{b:.1f}\nn={len(g)}" for b, g in zip(bands, groups,
                                                                            strict=True)])
    ax.set_xlim(-0.6, len(bands) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set(title="Prediction error by true band", xlabel="True band",
           ylabel="Unrounded prediction minus truth")


def coverage_by_band(ax: Axes, rows: pd.DataFrame, report: dict[str, Any]) -> None:
    intervals = report["intervals"]
    labels = {"low": "Up to 5.5", "mid": "6.0 to 7.0", "high": "7.5 and up"}
    shown = [(labels[k], v) for k, v in intervals["by_band"].items() if v["n"]]
    values = [entry["coverage"] for _, entry in shown]
    ax.bar(range(len(shown)), values, width=0.4, color=BLUE, zorder=2)
    for position, value in enumerate(values):
        ax.annotate(f"{value:.0%}", (position, value), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=INK)
    nominal = intervals["nominal_coverage"]
    ax.axhline(nominal, **(REFERENCE | {"zorder": 3}))
    ax.annotate(f"nominal {nominal:.0%}", (1, nominal), xycoords=("axes fraction", "data"),
                xytext=(4, 0), textcoords="offset points", va="center", color=MUTED)
    ax.set_xticks(range(len(shown)), [f"{name}\nn={entry['n']}" for name, entry in shown])
    ax.set_xlim(-0.6, len(shown) - 0.4)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.set(title="Interval coverage by true band", xlabel="True band",
           ylabel="Essays inside the interval")


def confusion_matrix(ax: Axes, rows: pd.DataFrame, report: dict[str, Any]) -> None:
    truth, predicted = (2 * rows[c].to_numpy() for c in ("overall", "rounded"))
    low, high = int(min(truth.min(), predicted.min())), int(max(truth.max(), predicted.max()))
    size = high - low + 1
    counts = np.zeros((size, size), dtype=int)
    indices = [np.rint(v).astype(int) - low for v in (truth, predicted)]
    np.add.at(counts, tuple(indices), 1)
    top = counts.max()
    ax.imshow(np.ma.masked_equal(counts, 0), cmap=BLUES, vmin=0, vmax=top, origin="lower")
    for i, j in zip(*np.nonzero(counts), strict=True):
        color = "#ffffff" if counts[i, j] > 0.55 * top else INK
        ax.text(j, i, counts[i, j], ha="center", va="center", color=color, fontsize=8.5)
    ticks = [f"{(low + k) / 2:.1f}" for k in range(size)]
    ax.set_xticks(range(size), ticks)
    ax.set_yticks(range(size), ticks)
    ax.set_xticks(np.arange(size + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(size + 1) - 0.5, minor=True)
    ax.tick_params(which="both", length=0)
    ax.grid(which="major", visible=False)
    ax.grid(which="minor", color=GRID, linewidth=0.8)
    ax.set(title="Essays by true and predicted band", xlabel="Predicted band (rounded)",
           ylabel="True band")


def reliability(ax: Axes, bins: list[dict[str, Any]], run: str) -> None:
    ax.plot([0, 1], [0, 1], **REFERENCE)
    ax.annotate("Dashed: perfect calibration", (0.98, 0.03), ha="right", color=MUTED)
    x, y = ([entry[key] for entry in bins] for key in ("mean_predicted", "observed"))
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE,
            markeredgewidth=1.5, zorder=3)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal",
           title=f"Threshold probabilities, {run}", xlabel="Predicted P(band above threshold)",
           ylabel="Observed share")


def ablation_deltas(study: dict[str, Any]) -> Figure:
    """One panel per track: ΔMAE of every variant with its 95% bootstrap interval."""
    tracks = list(study["base_metrics"])
    names = [variant["change"] for variant in study["variants"]]
    figure, axes = plt.subplots(
        1, len(tracks), figsize=(4.2 * len(tracks) + 2.4, 1.6 + 0.36 * len(names)),
        sharey=True, sharex=True, squeeze=False, layout="constrained",
    )
    for ax, track in zip(axes[0], tracks, strict=True):
        ax.axvline(0, **REFERENCE)
        for row, variant in enumerate(study["variants"]):
            result = variant["tracks"][track]
            ax.plot(result["ci_95"], [row, row], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.scatter(result["delta_mae"], row, s=56, color=BLUE, edgecolor=SURFACE,
                       linewidth=1.5, zorder=3)
        ax.set_yticks(range(len(names)), names)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set(title=TRACK_NAMES[track], xlabel="Change in MAE (right is worse)")
    axes[0][0].invert_yaxis()
    _note(figure, study["n_rows"], study["small_sample"])
    return figure


def _save(figure: Figure, folder: Path, name: str) -> list[Path]:
    paths = [folder / f"{name}.{suffix}" for suffix in ("png", "svg")]
    folder.mkdir(parents=True, exist_ok=True)
    for path in paths:
        # A fixed date keeps the SVG identical between runs.
        options = {"metadata": {"Date": None}} if path.suffix == ".svg" else {"dpi": 200}
        figure.savefig(path, bbox_inches="tight", **options)
    plt.close(figure)
    return paths


def _single(
    draw: Callable[[Axes], None], report: dict[str, Any], size: tuple[float, float]
) -> Figure:
    figure, ax = plt.subplots(figsize=size, layout="constrained")
    draw(ax)
    ax.set_title(f"{ax.get_title(loc='left')}\n{TRACK_NAMES[report['track']]}")
    _note(figure, report["n_rows"], report["small_sample"])
    return figure


def export(artifacts_dir: Path, name: str) -> list[Path]:
    """Write every figure the saved files of run ``name`` allow, and return their paths."""
    folder = Path(artifacts_dir) / "figures"
    written: list[Path] = []
    with plt.rc_context(STYLE):
        for path in sorted(experiment_dir(artifacts_dir, name).glob("track_*/metrics.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            rows = load_parquet(path.with_name("predictions.parquet"))
            stem = f"{name}_{path.parent.name}"
            for draw, size in (
                (residuals_by_band, (8.4, 4.4)), (coverage_by_band, (5, 4)),
                (confusion_matrix, (5.4, 5.4)),
            ):
                figure = _single(
                    lambda ax, draw=draw, rows=rows, report=report: draw(ax, rows, report),
                    report, size,
                )
                written += _save(figure, folder, f"{stem}_{draw.__name__}")
            for run, neural in report["neural"].items():
                bins = neural.get("reliability")
                if bins:
                    figure = _single(
                        lambda ax, bins=bins, run=run: reliability(ax, bins, run), report, (5, 5)
                    )
                    written += _save(figure, folder, f"{stem}_reliability_{run}")
        study = Path(artifacts_dir) / "ablations" / f"{name}.json"
        if study.is_file():
            figure = ablation_deltas(json.loads(study.read_text(encoding="utf-8")))
            written += _save(figure, folder, f"{name}_ablations")
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    written = export(config.data.artifacts_dir, config.name)
    if not written:
        print(
            f"No saved results for {config.name}. Run this first: "
            f"python scripts/run_pipeline.py --config {args.config.as_posix()}"
        )
        return 1
    print(f"{len(written)} files written to {Path(config.data.artifacts_dir) / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
