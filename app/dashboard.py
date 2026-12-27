"""Streamlit Examiner and Research Studio (4 tabs).

Start with ``streamlit run app/dashboard.py``. ``VERISCORE_ARTIFACTS`` and ``VERISCORE_RUN`` choose
the artifacts folder and the run that scores essays. Essays stay in session memory.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import charts
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from veriscore.api.schemas import AnalyzeResponse, FactualReport, ModelTier, PredictRequest

logger = logging.getLogger(__name__)

TBD = "TBD (awaiting GPU run)"
CODE_CHECK = "Code check, not a result"
SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_essays.csv"
OWN_ESSAY = "My own essay"
TASKS = {"task1": "Task 1", "task2": "Task 2"}
TIERS = {
    ModelTier.FULL_ENSEMBLE: "Full ensemble: neural and tabular models",
    ModelTier.TABULAR_ONLY: "Reduced model: tabular models only",
    ModelTier.HEURISTIC_FALLBACK: "No trained model: rule-based estimate",
}
PLANNED_RUNS = ("baseline_v1", "v2_deberta_multitask", "v2_modernbert", "ensemble_stack")
METRICS = {
    "mae_raw": "MAE",
    "mae_rounded": "MAE, rounded",
    "rmse": "RMSE",
    "qwk": "QWK",
    "exact_acc": "Exact band",
    "within_half_acc": "Within 0.5",
}
PROFILE_FEATURES = {
    "word_count": "Words",
    "avg_sent_len": "Words per sentence",
    "lex_mtld": "Lexical diversity (MTLD)",
    "long_word_ratio": "Share of long words",
    "coh_connective_categories": "Kinds of connectives",
    "syn_subordinator_rate": "Subordinator rate",
}
SLICE_TYPES = {
    "task_type": "Task",
    "band_range": "Band range",
    "band": "Band",
    "word_count": "Essay length",
    "prompt_cluster": "Prompt",
}


def artifacts_dir() -> Path:
    return Path(os.environ.get("VERISCORE_ARTIFACTS") or "artifacts")


@st.cache_resource(show_spinner="Loading the scoring model")
def load_service(folder: str, run: str | None) -> Any:
    from veriscore.api.service import ScoringService

    return ScoringService(Path(folder), run)


def get_service() -> Any:
    return load_service(str(artifacts_dir()), os.environ.get("VERISCORE_RUN") or None)


def palette() -> charts.Palette:
    return charts.DARK if st.context.theme.type == "dark" else charts.LIGHT


# --- Saved results -----------------------------------------------------------------------------


def dig(data: Any, *keys: str) -> Any:
    """Nested lookup that returns None when any level is absent."""
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("cannot read %s", path)
        return None


def load_reports(folder: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Every readable ``metrics.json``, keyed by (run, track).

    Ablation variants (``__`` in the name) are left to the ablation table.
    """
    reports = {}
    for path in sorted(folder.glob("experiments/*/track_*/metrics.json")):
        run, track = path.parents[1].name, path.parent.name.removeprefix("track_").upper()
        report = None if "__" in run else read_json(path)
        if isinstance(report, dict):
            reports[run, track] = report
    return reports


def track_file(run: str, track: str, name: str) -> Path:
    return artifacts_dir() / "experiments" / run / f"track_{track.lower()}" / name


def read_table(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError):
        return None


def cell(value: Any, digits: int = 3) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.{digits}f}"


# --- Shared display ----------------------------------------------------------------------------


def show_chart(figure: Any, key: str, table: pd.DataFrame | None = None) -> None:
    st.plotly_chart(figure, theme="streamlit", config=charts.CHART_CONFIG, key=key)
    if table is not None:
        with st.expander("Show as a table"):
            st.dataframe(table, hide_index=True)


def show_tier(tier: ModelTier, reason: str | None) -> None:
    st.html(charts.badge(TIERS[ModelTier(tier)], reason, tier == ModelTier.FULL_ENSEMBLE))


# --- Tab 1 -------------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_samples(path: str, modified: float) -> list[dict[str, str]]:
    from veriscore.data.ingest import prepare_frame, read_csv

    frame = prepare_frame(read_csv(Path(path)), require_target=False).frame
    columns = ["id", "task_type", "prompt", "image_description", "essay"]
    return frame[columns].fillna("").astype(str).to_dict("records")


def _samples() -> dict[str, dict[str, str]]:
    if not SAMPLE_CSV.is_file():
        return {}
    try:
        rows = load_samples(str(SAMPLE_CSV), SAMPLE_CSV.stat().st_mtime)
    except (OSError, ValueError):
        logger.warning("cannot read %s", SAMPLE_CSV)
        return {}
    return {
        f"Sample {row['id']}, {TASKS[row['task_type']]}: {row['prompt'][:60]}": row for row in rows
    }


def _fill_from_sample() -> None:
    row = _samples().get(st.session_state["sample"])
    empty = {"prompt": "", "image_description": "", "essay": ""}
    for name in empty:
        st.session_state[name] = (row or empty)[name]
    if row:
        st.session_state["task"] = row["task_type"]


def _essay_form(service: Any) -> None:
    samples = _samples()
    if samples:
        st.selectbox(
            "Start from", [OWN_ESSAY, *samples], key="sample", on_change=_fill_from_sample
        )
    st.session_state.setdefault("task", "task2")
    task = st.radio(
        "Task", list(TASKS), format_func=TASKS.__getitem__, horizontal=True, key="task"
    )
    prompt = st.text_area("Question", key="prompt", height=110, max_chars=20_000)
    description = ""
    if task == "task1":
        description = st.text_area(
            "Description of the chart or diagram",
            key="image_description",
            height=110,
            max_chars=20_000,
            help="Figures in the essay are checked against this text.",
        )
    essay = st.text_area("Essay", key="essay", height=320, max_chars=20_000)
    if not st.button("Score essay", type="primary"):
        return
    st.session_state.pop("analysis", None)
    missing = [name for name, text in (("question", prompt), ("essay", essay)) if not text.strip()]
    if missing:
        st.error(f"Add the {' and the '.join(missing)}, then score again.")
        return
    try:
        request = PredictRequest(
            prompt=prompt, essay=essay, image_description=description, task_type=task
        )
        with st.spinner("Scoring the essay"):
            st.session_state["analysis"] = (request, service.analyze(request))
    except ValidationError:
        st.error("The question, description and essay can each hold up to 20,000 characters.")
    except Exception:
        # The message could quote the essay, so it goes neither to the page nor to the log.
        logger.error("scoring failed")
        st.error("The model could not score this essay. Check that the run's artifacts are intact.")


def _show_result(request: PredictRequest, result: AnalyzeResponse, p: charts.Palette) -> None:
    score = result.prediction
    band = score.interval
    interval = (band.lower, band.upper, band.nominal_coverage) if band else None
    st.html(charts.band_ruler(score.overall_raw, score.overall, interval))
    show_tier(score.model_tier, score.fallback_reason)
    if score.warnings:
        st.html(charts.bullet_list(score.warnings))

    st.subheader("Criteria")
    if score.rubric:
        scores = score.rubric.model_dump()
        table = pd.DataFrame(
            {"Criterion": list(charts.RUBRIC_NAMES.values()),
             "Band": [f"{scores[key]:.1f}" for key in charts.RUBRIC_NAMES]}
        )
        show_chart(charts.rubric_radar(scores, p), "rubric", table)
    else:
        st.caption(
            "Not available. Scores for the four criteria need a trained neural model."
        )

    st.subheader("What to work on")
    if result.tips:
        st.html(charts.bullet_list(result.tips))
        st.caption("Rules of thumb based on the scores and text statistics. They do not promise "
                   "a higher band.")
    else:
        st.caption("No suggestions for this essay.")


def _show_essay(request: PredictRequest, result: AnalyzeResponse) -> None:
    factual = result.factual
    checked = factual is not None and bool(request.image_description.strip())
    numbers = [(n.start, n.end, n.supported) for n in factual.numbers] if checked else []
    shading = [(a.start, a.end, a.score) for a in result.attributions]
    if request.task_type == "task1":
        marked, figures = st.columns([3, 2], gap="large")
    else:
        marked, figures = st.container(), None
    with marked:
        st.subheader("Marked essay")
        if shading or numbers:
            st.html(charts.essay_key(bool(shading), bool(numbers)))
        st.html(charts.marked_essay(request.essay, shading, numbers))
        if shading:
            st.caption("Shading shows what the model reacts to, not what caused the score.")
        else:
            st.caption("Word shading needs a trained neural model.")
    if figures is not None:
        with figures:
            _show_figures(request, factual if checked else None)


def _show_figures(request: PredictRequest, factual: FactualReport | None) -> None:
    st.subheader("Figures")
    if factual is None:
        st.caption(
            "The description contains no figures to check against."
            if request.image_description.strip()
            else "Add a description of the chart to check the figures in the essay."
        )
        return
    found = sum(number.supported for number in factual.numbers)
    st.write(f"{found} of {len(factual.numbers)} figures in the essay appear in the description.")
    if factual.missing:
        st.write("In the description, but not in the essay:")
        st.html(charts.bullet_list(factual.missing))
    st.caption("The check compares numbers only. A figure marked ? can still be right, for "
               "example a correct sum.")


def render_essay_studio(service: Any, p: charts.Palette) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        _essay_form(service)
        st.caption("Essays stay in memory for this session. The app does not save them.")
    analysis = st.session_state.get("analysis")
    with right:
        if analysis:
            _show_result(*analysis, p)
        else:
            st.subheader("No score yet")
            st.write("Enter a question and an essay, then select Score essay.")
    if analysis:
        _show_essay(*analysis)


# --- Tab 2 -------------------------------------------------------------------------------------


def _show_contributions(result: AnalyzeResponse, p: charts.Palette) -> None:
    if not result.contributions:
        st.caption("Not available for this model. Contributions need trained tabular models.")
        return
    items = [(item.feature, item.contribution) for item in result.contributions]
    table = pd.DataFrame(
        [(charts.feature_label(c.feature), c.value, c.contribution) for c in result.contributions],
        columns=["Feature", "Value in this essay", "Contribution, bands"],
    )
    show_chart(
        charts.contribution_waterfall(items, result.prediction.overall_raw, p), "waterfall", table
    )
    st.caption("The starting point is the score minus the contributions listed here. Contributions "
               "show how the model behaves, not what caused the band.")


def _show_importance(service: Any, p: charts.Palette) -> None:
    bundle = service.bundle
    if bundle is None:
        st.write(TBD)
        return
    table = read_table(track_file(service.run_name, bundle.track, "importance.parquet"))
    if table is None or table.empty:
        st.caption("This run has no saved feature importance.")
        return
    report = read_json(track_file(service.run_name, bundle.track, "metrics.json"))
    if dig(report, "small_sample"):
        st.caption(f"{CODE_CHECK}: {dig(report, 'n_rows')} essays.")
    table = table.sort_values("mean_abs_contribution", ascending=False)
    top = table.head(15)
    names = [charts.feature_label(name) for name in top["feature"]]
    figure = charts.horizontal_bars(
        names, top["mean_abs_contribution"].tolist(), "Mean absolute contribution, bands", p,
        digits=3,
    )
    show_chart(figure, "importance", table)


def _show_profile(service: Any, result: AnalyzeResponse, p: charts.Palette) -> None:
    reference = getattr(service.bundle, "band_reference", None)
    if reference is None or reference.empty:
        st.caption("Not available without a trained model.")
        return
    bands = [float(band) for band in reference.index]
    band = st.selectbox(
        "Compare with band", bands, index=len(bands) - 1, format_func=lambda b: f"{b:.1f}"
    )
    usable = [f for f in PROFILE_FEATURES if f in reference and f in result.features]
    for start in range(0, len(usable), 3):
        for column, name in zip(st.columns(3), usable[start : start + 3], strict=False):
            with column:
                st.markdown(f"**{PROFILE_FEATURES[name]}**: {result.features[name]:.3g}")
                figure = charts.feature_by_band(reference[name], result.features[name], band, p)
                show_chart(figure, f"profile_{name}")
    shared = [name for name in reference if name in result.features]
    essay = pd.Series({name: result.features[name] for name in shared}, dtype=float)
    mean = reference.loc[band, shared].astype(float)
    with st.expander("Show every feature as a table"):
        st.dataframe(
            pd.DataFrame(
                {"Feature": [charts.feature_label(name) for name in shared],
                 "This essay": essay.to_numpy(), f"Mean at band {band:.1f}": mean.to_numpy(),
                 "Difference": (essay - mean).to_numpy()}
            ),
            hide_index=True,
        )
    st.caption("Dots are training means per band and the dashed line is this essay. Matching a "
               "band's mean does not give an essay that band.")


def render_feature_inspector(service: Any, p: charts.Palette) -> None:
    analysis = st.session_state.get("analysis")
    st.subheader("Contributions for this essay")
    if analysis:
        _show_contributions(analysis[1], p)
    else:
        st.write("Score an essay in Essay studio to see its contributions.")
    st.subheader("Most used features")
    _show_importance(service, p)
    st.subheader("Profile against a band")
    if analysis:
        _show_profile(service, analysis[1], p)
    else:
        st.write("Score an essay in Essay studio to compare it with a band.")


# --- Tab 3 -------------------------------------------------------------------------------------


def results_table(reports: dict[tuple[str, str], dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for (run, track), report in reports.items():
        rows.append(
            {
                "Run": run,
                "Track": track,
                "Status": CODE_CHECK if report.get("small_sample") else "Result",
                "Essays": str(report.get("n_rows", "n/a")),
                "Model": str(report.get("model_tier", "n/a")),
                **{
                    label: cell(dig(report, "metrics", "half_up", key))
                    for key, label in METRICS.items()
                },
                "Coverage": cell(dig(report, "intervals", "coverage")),
                "Interval width": cell(dig(report, "intervals", "mean_width"), 2),
            }
        )
    done = {run for run, _ in reports}
    columns = list(rows[0]) if rows else ["Run", "Track", "Status", *METRICS.values()]
    for run in PLANNED_RUNS:
        if run not in done:
            rows.append({**dict.fromkeys(columns, "TBD"), "Run": run, "Status": TBD})
    return pd.DataFrame(rows, columns=columns)


def _real(reports: dict[tuple[str, str], dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {key: report for key, report in reports.items() if report.get("small_sample") is False}


def _show_comparisons(real: dict[tuple[str, str], dict[str, Any]], p: charts.Palette) -> None:
    rows = []
    for (run, track), report in real.items():
        test = dig(report, "comparison", "mae_raw")
        if dig(report, "comparison", "available") and test:
            rows.append(
                {"label": f"{run}, track {track}", "difference": test["difference"],
                 "lower": test["ci_95"][0], "upper": test["ci_95"][1],
                 "Wilcoxon p": test["wilcoxon_p"], "reference": report["comparison"]["reference"]}
            )
    if not rows:
        st.write(TBD)
        return
    table = pd.DataFrame(rows)
    show_chart(charts.comparison_forest(table, p), "comparison", table)
    st.caption("Paired bootstrap on identical essays and folds, 95% interval. Track B resamples "
               "whole prompts. An interval that contains 0 shows no clear difference.")


def _show_gap(real: dict[tuple[str, str], dict[str, Any]]) -> None:
    rows = []
    for run in dict.fromkeys(run for run, _ in real):
        a, b = (dig(real.get((run, t)), "metrics", "half_up", "mae_raw") for t in "AB")
        if a is not None and b is not None:
            rows.append({"Run": run, "MAE, track A": cell(a), "MAE, track B": cell(b),
                         "Gap (B minus A)": f"{b - a:+.3f}"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("A positive gap means larger errors on prompts the model has not seen.")
    else:
        st.write(TBD)


def _show_ablations(p: charts.Palette) -> None:
    shown = False
    for path in sorted((artifacts_dir() / "ablations").glob("*.json")):
        study = read_json(path)
        rows = [
            {
                "Variant": variant.get("name"),
                "Track": track,
                "What changes": variant.get("change"),
                "Change in MAE": dig(result, "delta_mae"),
                "95% from": (dig(result, "ci_95") or [None, None])[0],
                "95% to": (dig(result, "ci_95") or [None, None])[1],
                "Holm p": dig(result, "holm_p"),
                "Change in QWK": dig(result, "delta_qwk"),
            }
            for variant in dig(study, "variants") or []
            for track, result in (variant.get("tracks") or {}).items()
        ]
        if not rows:
            continue
        shown = True
        table = pd.DataFrame(rows)
        st.markdown(f"**Compared with {path.stem}**")
        if study.get("small_sample") is not False:
            st.caption(CODE_CHECK)
            st.dataframe(table, hide_index=True)
            continue
        forest = pd.DataFrame(
            {"label": table["Variant"] + ", track " + table["Track"],
             "difference": table["Change in MAE"], "lower": table["95% from"],
             "upper": table["95% to"]}
        ).dropna()
        show_chart(charts.comparison_forest(forest, p), f"ablation_{path.stem}")
        st.dataframe(table, hide_index=True)
    if shown:
        st.caption("Each row changes one component on identical folds. Holm p corrects for the "
                   "number of comparisons.")
    else:
        st.write(TBD)


def render_benchmark_lab(
    reports: dict[tuple[str, str], dict[str, Any]], p: charts.Palette
) -> None:
    st.subheader("Results by run")
    st.dataframe(results_table(reports), hide_index=True)
    st.caption("Out-of-fold results. Track A mixes prompts across folds. Track B holds out whole "
               "prompts.")
    if any(report.get("small_sample") for report in reports.values()):
        st.caption(f"{CODE_CHECK}: the run had too few essays to say anything about quality, so it "
                   "is left out of the charts.")
    real = _real(reports)
    if real:
        metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.__getitem__)
        table = pd.DataFrame(
            [{"run": run, "track": track, metric: dig(report, "metrics", "half_up", metric)}
             for (run, track), report in real.items()]
        ).astype({metric: float})
        if table[metric].notna().any():
            show_chart(charts.runs_by_track(table, metric, METRICS[metric], p), "runs", table)
    st.subheader("Change against the reference run")
    _show_comparisons(real, p)
    st.subheader("Seen and unseen prompts")
    _show_gap(real)
    st.subheader("Ablations")
    _show_ablations(p)


# --- Tab 4 -------------------------------------------------------------------------------------


def _show_reliability(report: dict[str, Any], charted: bool, p: charts.Palette) -> None:
    curves = {
        run: pd.DataFrame(values["reliability"])
        for run, values in (report.get("neural") or {}).items()
        if dig(values, "reliability")
    }
    if not curves:
        st.caption("Not available. Threshold probabilities come from the neural models.")
        return
    table = pd.concat([rows.assign(run=run) for run, rows in curves.items()], ignore_index=True)
    if not charted:
        st.dataframe(table, hide_index=True)
        return
    # Empty bins have no position on the chart.
    shown = {
        run: rows.dropna(subset=["mean_predicted", "observed"])
        for run, rows in list(curves.items())[:3]
    }
    show_chart(charts.reliability(shown, p), "reliability", table)


def _show_coverage(report: dict[str, Any], charted: bool, p: charts.Palette) -> None:
    names = {"low": "Up to 5.5", "mid": "6.0 to 7.0", "high": "7.5 and up"}
    by_band = dig(report, "intervals", "by_band") or {}
    table = pd.DataFrame(
        [{"label": names[name], "coverage": dig(by_band, name, "coverage"),
          "mean width": dig(by_band, name, "mean_width"), "essays": dig(by_band, name, "n")}
         for name in names if dig(by_band, name, "n")]
    )
    if table.empty:
        st.caption("This run has no interval results.")
    elif charted:
        nominal = dig(report, "intervals", "nominal_coverage") or 0.9
        show_chart(charts.coverage_bars(table, nominal, p), "coverage", table)
    else:
        st.dataframe(table, hide_index=True)


def _show_slices(report: dict[str, Any], charted: bool, p: charts.Palette) -> None:
    table = pd.DataFrame(report.get("slices") or [])
    if table.empty:
        st.caption("This run has no slice results.")
        return
    if charted:
        kinds = [kind for kind in SLICE_TYPES if kind in set(table["slice_type"])]
        kind = st.selectbox("Group essays by", kinds, format_func=SLICE_TYPES.__getitem__)
        rows = table[table["slice_type"] == kind]
        if len(rows) > 20:
            rows = rows.nlargest(20, "n")
            st.caption("The 20 largest groups.")
        names = [
            f"{TASKS.get(row.slice, row.slice)} (n = {row.n}{', small' if row.small else ''})"
            for row in rows.itertuples()
        ]
        figure = charts.horizontal_bars(
            names, rows["mae"].tolist(), "MAE, bands", p, faded=rows["small"].tolist()
        )
        show_chart(figure, "slices", rows)
        if rows["small"].any():
            st.caption("Pale bars rest on few essays.")
    else:
        st.dataframe(table, hide_index=True)


def render_diagnostics(
    reports: dict[tuple[str, str], dict[str, Any]], p: charts.Palette
) -> None:
    if not reports:
        st.subheader("No finished run yet")
        st.write(TBD)
        st.write("Run the pipeline to fill this tab:")
        st.code("python scripts/run_pipeline.py --config configs/baseline_v1.yaml", language="bash")
        return
    run, track = st.selectbox(
        "Run", list(reports), format_func=lambda key: f"{key[0]}, track {key[1]}"
    )
    report = reports[run, track]
    charted = report.get("small_sample") is False
    if not charted:
        st.warning(
            f"{CODE_CHECK}. This run has {report.get('n_rows', 'too few')} essays, so the tab "
            "shows tables without charts."
        )
    predictions = read_table(track_file(run, track, "predictions.parquet"))
    if predictions is None:
        st.error("The predictions file of this run is missing or damaged. Run the pipeline again.")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Interval coverage by band")
        _show_coverage(report, charted, p)
    if charted and predictions is not None:
        with right:
            st.subheader("Errors by band")
            errors = (predictions["raw"] - predictions["overall"]).groupby(predictions["overall"])
            table = errors.describe().reset_index().rename(columns={"overall": "true band"})
            show_chart(charts.residuals_by_band(predictions, p), "residuals", table)
            st.caption("Any imperfect model scores low bands too high and high bands too low.")
        with left:
            st.subheader("True and predicted bands")
            counts = predictions.groupby(["overall", "rounded"]).size().rename("essays")
            show_chart(charts.confusion(predictions, p), "confusion", counts.reset_index())
    with right:
        st.subheader("Probability calibration")
        _show_reliability(report, charted, p)
    if not charted and predictions is not None:
        st.subheader("Predictions")
        columns = ["id", "overall", "raw", "rounded", "lower", "upper"]
        st.dataframe(predictions[columns], hide_index=True)
    st.subheader("Errors by group")
    _show_slices(report, charted, p)


def main() -> None:
    st.set_page_config(page_title="VeriScore IELTS", page_icon="📝", layout="wide")
    p = palette()
    st.html(charts.css(p))
    st.title("VeriScore IELTS")
    st.write("Estimates the band of an IELTS Writing essay and shows how certain the estimate is. "
             "This is a research tool, not an official score.")
    try:
        service = get_service()
    except Exception as error:
        logger.exception("the scoring service did not start")
        st.error(f"The scoring model did not load ({type(error).__name__}). Check "
                 "VERISCORE_ARTIFACTS and VERISCORE_RUN, then restart the app.")
        st.stop()
    show_tier(service.tier, service.fallback_reason)
    reports = load_reports(artifacts_dir())
    studio, inspector, benchmark, diagnostics = st.tabs(
        ["Essay studio", "Feature inspector", "Benchmark lab", "Diagnostics"]
    )
    with studio:
        render_essay_studio(service, p)
    with inspector:
        render_feature_inspector(service, p)
    with benchmark:
        render_benchmark_lab(reports, p)
    with diagnostics:
        render_diagnostics(reports, p)


if __name__ == "__main__":
    main()
