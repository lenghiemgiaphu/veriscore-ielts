"""Phase 5 tests: the Streamlit app with a stand-in scoring service and saved results."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from veriscore.api import schemas, service
from veriscore.pipeline import ScoringBundle
from veriscore.utils.io import save_json

APP = Path(__file__).resolve().parents[1] / "app"
TBD = "TBD (awaiting GPU run)"
CODE_CHECK = "Code check, not a result"
ATTACK = 'In 2010 <script>alert(1)</script> <img src=x onerror="alert(2)"> 40% & 55 rose.'


class FakeBundle:
    track = "A"
    band_reference = pd.DataFrame(
        {"word_count": [180.0, 260.0], "lex_mtld": [60.0, 90.0]}, index=[5.0, 7.0]
    )


class FakeService:
    """Same interface as ScoringService. ``full`` adds everything a neural model provides."""

    full = False

    def __init__(self, artifacts_dir, run=None) -> None:
        self.tier = schemas.ModelTier.HEURISTIC_FALLBACK
        self.fallback_reason = "no trained model was found"
        self.bundle, self.run_name = None, None
        if self.full:
            self.tier, self.fallback_reason = schemas.ModelTier.FULL_ENSEMBLE, None
            self.bundle, self.run_name = FakeBundle(), "big"

    def analyze(self, request):
        essay, extra = request.essay, {}
        prediction = {"overall": 6.5, "overall_raw": 6.42}
        if self.full:
            prediction |= {
                "rubric": schemas.RubricScores(tr=6, cc=6.5, lr=7, gra=6),
                "interval": schemas.Interval(lower=5.6, upper=7.4, nominal_coverage=0.9),
            }
            extra = {
                "attributions": [
                    schemas.TokenAttribution(token="In", score=0.4, start=0, end=2),
                    schemas.TokenAttribution(token="<script>", score=-0.2, start=8, end=16),
                ],
                "contributions": [
                    schemas.FeatureContribution(feature="word_count", value=210, contribution=0.5),
                    schemas.FeatureContribution(feature="lex_mtld", value=70, contribution=-0.2),
                ],
            }
        at = essay.find("40%")
        if at >= 0 and request.image_description:
            check = schemas.NumberCheck(
                text="40%", value=40, kind="percentage", supported=False, start=at, end=at + 3
            )
            extra["factual"] = schemas.FactualReport(
                precision=0, recall=0, numbers=[check], missing=["<b>12</b>"]
            )
        tier = {"model_tier": self.tier, "fallback_reason": self.fallback_reason}
        return schemas.AnalyzeResponse(
            **tier,
            prediction=schemas.PredictResponse(
                **tier, task_type=request.task_type, warnings=["Be <i>careful</i>"], **prediction
            ),
            features={"word_count": 210.0, "lex_mtld": 70.0},
            tips=["Link the ideas"],
            **extra,
        )


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(APP))
    monkeypatch.setenv("VERISCORE_ARTIFACTS", str(tmp_path))
    monkeypatch.delenv("VERISCORE_RUN", raising=False)
    monkeypatch.setattr(service, "ScoringService", FakeService)
    monkeypatch.setattr(FakeService, "full", False)
    st.cache_resource.clear()
    yield AppTest.from_file(str(APP / "dashboard.py"), default_timeout=30)
    st.cache_resource.clear()


def text_of(app) -> str:
    kinds = ("title", "subheader", "markdown", "html", "caption", "warning", "error")
    return "\n".join(str(item.value) for kind in kinds for item in app.get(kind))


def score(app, essay: str, task: str = "task1", description: str = "It was 12 in 2010."):
    app.run()
    app.radio(key="task").set_value(task).run()
    app.text_area(key="prompt").set_value("Describe the chart.")
    app.text_area(key="essay").set_value(essay)
    if task == "task1":
        app.text_area(key="image_description").set_value(description)
    return app.button[0].click().run()


def write_run(folder: Path, name: str, rows: int, small: bool, track: str = "A") -> None:
    rng = np.random.default_rng(0)
    truth = 5 + 0.5 * (np.arange(rows) % 6)
    raw = np.clip(truth + rng.normal(0, 0.4, rows), 1, 9)
    target = folder / "experiments" / name / f"track_{track.lower()}"
    target.mkdir(parents=True)
    pd.DataFrame(
        {"id": [str(i) for i in range(rows)], "overall": truth, "raw": raw,
         "rounded": np.floor(2 * raw + 0.5) / 2, "lower": raw - 1, "upper": raw + 1}
    ).to_parquet(target / "predictions.parquet")
    pd.DataFrame(
        {"feature": ["word_count", "lex_mtld"], "mean_abs_contribution": [0.3, 0.1]}
    ).to_parquet(target / "importance.parquet")
    test = {"difference": -0.03, "ci_95": [-0.05, -0.01], "wilcoxon_p": 0.02}
    bins = [
        {"bin_lower": 0.0, "bin_upper": 0.5, "mean_predicted": 0.2, "observed": 0.25, "n": 40},
        {"bin_lower": 0.5, "bin_upper": 1.0, "mean_predicted": None, "observed": None, "n": 0},
    ]
    save_json(
        {
            "small_sample": small,
            "n_rows": rows,
            "model_tier": "full_ensemble",
            "metrics": {"half_up": {"mae_raw": 0.4321, "qwk": None}},
            "neural": {"v2": {"ece": 0.05, "reliability": bins}},
            "intervals": {
                "nominal_coverage": 0.9, "coverage": 0.91, "mean_width": 2.0,
                "by_band": {"low": {"n": 0, "coverage": None, "mean_width": None},
                            "mid": {"n": rows, "coverage": 0.91, "mean_width": 2.0}},
            },
            "comparison": {"reference": "baseline_v1", "available": True, "mae_raw": test},
            "slices": [{"slice_type": "task_type", "slice": "task1", "n": rows, "mae": 0.4,
                        "bias": 0.0, "coverage": 0.9, "small": small}],
        },
        target / "metrics.json",
    )


def test_boots_without_artifacts(app) -> None:
    app.run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == [
        "Essay studio", "Feature inspector", "Benchmark lab", "Diagnostics",
    ]
    text = text_of(app)
    assert "No trained model: rule-based estimate" in text
    assert "no trained model was found" in text
    assert TBD in text and not app.get("plotly_chart")
    results = app.dataframe[0].value
    assert set(results["Status"]) == {TBD} and "baseline_v1" in set(results["Run"])


def test_scoring_shows_band_and_what_is_missing(app) -> None:
    score(app, "Prices rose.", task="task2")
    text = text_of(app)
    assert not app.exception
    assert "<strong>6.5</strong>" in text and "No interval" in text
    assert "Scores for the four criteria need a trained neural model" in text
    assert "Word shading needs a trained neural model" in text
    assert "Link the ideas" in text and "do not promise" in text


def test_full_model_shows_interval_and_charts(app, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(FakeService, "full", True)
    write_run(tmp_path, "big", 120, small=False)
    score(app, ATTACK)
    text = text_of(app)
    assert not app.exception
    assert "90% interval 5.6 to 7.4" in text and "Full ensemble" in text
    assert "0 of 1 figures" in text and 'aria-label="not found in the description"' in text
    # Radar, waterfall, importance and two profile charts, then the charts of the saved run.
    assert len(app.get("plotly_chart")) >= 5 + 6


def test_user_text_is_escaped(app, monkeypatch) -> None:
    monkeypatch.setattr(FakeService, "full", True)
    score(app, ATTACK)
    html = "\n".join(item.value for item in app.get("html"))
    for raw in ("<script", "<img", "<b>12", "<i>careful"):
        assert raw not in html
    assert "&lt;script&gt;" in html and "&lt;b&gt;12&lt;/b&gt;" in html


def test_blank_essay_is_an_error_with_directions(app) -> None:
    score(app, "   ")
    assert app.error[0].value == "Add the essay, then score again."
    assert "analysis" not in app.session_state


def test_a_failing_model_does_not_leak_the_essay(app, monkeypatch, caplog) -> None:
    def fail(self, request):
        raise RuntimeError(request.essay)

    monkeypatch.setattr(FakeService, "analyze", fail)
    score(app, "A very private essay.", task="task2")
    assert "could not score" in app.error[0].value and not app.exception
    assert "very private" not in text_of(app) + caplog.text


def test_saved_runs_fill_the_result_tabs(app, tmp_path) -> None:
    write_run(tmp_path, "big", 120, small=False)
    write_run(tmp_path, "big", 120, small=False, track="B")
    write_run(tmp_path, "big__variant", 120, small=False)
    result = {"delta_mae": 0.01, "ci_95": [-0.01, 0.03], "holm_p": 1.0, "delta_qwk": None}
    variant = {"name": "no_factual", "change": "drop it", "tracks": {"A": result}}
    save_json({"small_sample": False, "variants": [variant]}, tmp_path / "ablations" / "big.json")
    app.run()
    assert not app.exception and not app.error
    results = app.dataframe[0].value.set_index("Run")
    assert results.loc["big", "MAE"].tolist() == ["0.432", "0.432"]
    assert results.loc["big", "QWK"].tolist() == ["n/a", "n/a"]
    assert "big__variant" not in results.index and results.loc["ensemble_stack", "Status"] == TBD
    assert "Compared with big" in text_of(app)
    # Runs, forest, ablations, then reliability, coverage, residuals, confusion and slices.
    assert len(app.get("plotly_chart")) == 8


def test_small_samples_are_labelled_and_never_charted(app, tmp_path) -> None:
    write_run(tmp_path, "tiny", 5, small=True)
    app.run()
    assert not app.exception
    assert app.dataframe[0].value.set_index("Run").loc["tiny", "Status"] == CODE_CHECK
    assert CODE_CHECK in app.warning[0].value
    assert not app.get("plotly_chart")


def test_damaged_files_do_not_break_the_app(app, tmp_path) -> None:
    write_run(tmp_path, "big", 120, small=False)
    folder = tmp_path / "experiments" / "big" / "track_a"
    (folder / "predictions.parquet").write_bytes(b"broken")
    broken = tmp_path / "experiments" / "other" / "track_a" / "metrics.json"
    broken.parent.mkdir(parents=True)
    broken.write_text("{", encoding="utf-8")
    app.run()
    assert not app.exception
    assert "missing or damaged" in app.error[0].value


def test_marked_essay_keeps_the_text(app) -> None:
    import re
    from html import unescape

    import charts

    text = "A <b> 40% rise\n& more 7."
    html = charts.marked_essay(text, [(0, 1, 1.0), (6, 9, -0.5), (90, 99, 1.0)], [(6, 9, True)])
    plain = re.sub(r"<sup.*?</sup>|<[^>]+>", "", html)
    assert unescape(plain) == text
    assert html.count("<sup") == 1 and "vs-num ok" in html and "vs-down" in html


def test_fake_matches_the_real_service() -> None:
    assert "band_reference" in ScoringBundle.__annotations__
    assert "track" in ScoringBundle.__annotations__
