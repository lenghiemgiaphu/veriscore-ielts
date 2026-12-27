"""Phase 4 tests: metrics, paired statistics and slices."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

from veriscore.evaluation.metrics import (
    coverage_by_band,
    interval_metrics,
    quadratic_weighted_kappa,
    regression_metrics,
    threshold_ece,
)
from veriscore.evaluation.slices import SLICE_COLUMNS, slice_metrics
from veriscore.evaluation.stats import paired_bootstrap_ci, wilcoxon_test

BANDS = np.arange(1.0, 9.5, 0.5)
THRESHOLDS = BANDS[:-1]


# --- Metrics -----------------------------------------------------------------------------------


def test_regression_metrics_by_hand() -> None:
    m = regression_metrics([6.0, 7.0, 8.0, 5.0], [6.2, 6.6, 7.0, 5.0], [6.0, 6.5, 7.0, 5.0])
    assert m["mae_raw"] == pytest.approx(1.6 / 4)
    assert m["mae_rounded"] == pytest.approx(1.5 / 4)
    assert m["rmse"] == pytest.approx(np.sqrt((0.04 + 0.16 + 1) / 4))
    assert (m["exact_acc"], m["within_half_acc"]) == (0.5, 0.75)


def test_agreement_with_scipy_and_sklearn() -> None:
    rng = np.random.default_rng(0)
    y = rng.choice(BANDS, 300)
    raw = np.clip(y + rng.normal(0, 1, 300), 1, 9)
    rounded = np.floor(2 * raw + 0.5) / 2
    m = regression_metrics(y, raw, rounded)
    reference = cohen_kappa_score(
        (2 * y).astype(int), (2 * rounded).astype(int), weights="quadratic", labels=range(2, 19)
    )
    assert m["qwk"] == pytest.approx(reference)
    assert m["pearson"] == pytest.approx(pearsonr(y, raw)[0])
    assert m["spearman"] == pytest.approx(spearmanr(y, raw)[0])


def test_qwk_extremes() -> None:
    assert quadratic_weighted_kappa([1, 9], [1, 9]) == pytest.approx(1)
    assert quadratic_weighted_kappa([1, 9], [9, 1]) == pytest.approx(-1)
    assert quadratic_weighted_kappa([5, 6, 7], [6, 6, 6]) == pytest.approx(0)
    with pytest.raises(ValueError, match="0.5 steps"):
        quadratic_weighted_kappa([6.0], [6.2])


@pytest.mark.parametrize("y", [[6.0], [6.0, 6.0, 6.0]])
def test_undefined_metrics_are_none(y) -> None:
    m = regression_metrics(y, y, y)
    assert m["qwk"] is m["pearson"] is m["spearman"] is None
    assert (m["mae_raw"], m["exact_acc"]) == (0.0, 1.0)
    json.dumps(m, allow_nan=False)


def test_bad_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([6.0], [np.nan], [6.0])
    with pytest.raises(ValueError, match="same length"):
        regression_metrics([6.0, 7.0], [6.0], [6.0])
    with pytest.raises(ValueError, match="no rows"):
        regression_metrics([], [], [])


def test_ece_perfect_and_badly_calibrated() -> None:
    y = np.array([1.0, 5.0, 9.0])
    outcome = (y[:, None] > THRESHOLDS).astype(float)
    assert threshold_ece(outcome, y) == 0.0
    assert threshold_ece(1 - outcome, y) == pytest.approx(1.0)
    # Always 0.5, while 8 of 16 thresholds are passed: calibrated on average.
    assert threshold_ece(np.full((1, 16), 0.5), [5.0]) == pytest.approx(0.0)
    # Band 9 passes every threshold, so confidence 0.7 is 0.3 too low.
    assert threshold_ece(np.full((2, 16), 0.7), [9.0, 9.0]) == pytest.approx(0.3)


def test_ece_is_small_for_sampled_outcomes() -> None:
    rng = np.random.default_rng(0)
    shares = rng.dirichlet(np.ones(17), 4000)
    y = np.array([rng.choice(BANDS, p=p) for p in shares])
    probabilities = np.clip(1 - np.cumsum(shares, axis=1)[:, :-1], 0, 1)
    calibrated = threshold_ece(probabilities, y)
    assert calibrated < 0.02 < threshold_ece(probabilities**3, y)


def test_ece_ignores_missing_rows() -> None:
    p = np.full((3, 16), 0.7)
    p[1, 4] = np.nan
    assert threshold_ece(p, [9.0, 1.0, 9.0]) == pytest.approx(0.3)
    assert threshold_ece(np.full((2, 16), np.nan), [6.0, 7.0]) is None
    with pytest.raises(ValueError, match="shape"):
        threshold_ece(np.zeros((2, 15)), [6.0, 7.0])


def test_interval_metrics() -> None:
    y, lower, upper = [5.0, 6.0, 7.0, 9.0], [5.0, 6.5, 6.0, 8.0], [6.0, 7.0, 8.0, 9.0]
    assert interval_metrics(y, lower, upper) == {"coverage": 0.75, "mean_width": 1.125}
    parts = coverage_by_band(y, lower, upper)
    assert parts["low"] == {"n": 1, "coverage": 1.0, "mean_width": 1.0}
    assert parts["mid"] == {"n": 2, "coverage": 0.5, "mean_width": 1.25}
    empty = coverage_by_band([6.0], [5.0], [7.0])["high"]
    assert empty == {"n": 0, "coverage": None, "mean_width": None}
    json.dumps(parts, allow_nan=False)
    edges = coverage_by_band([5.5, 6.0, 7.0, 7.5], [1.0] * 4, [9.0] * 4)
    assert [part["n"] for part in edges.values()] == [1, 2, 1]
    with pytest.raises(ValueError, match="exceed"):
        interval_metrics([6.0], [7.0], [5.0])


# --- Statistics --------------------------------------------------------------------------------


def test_bootstrap_sign_and_determinism() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 1.0, 200)
    better = base - rng.uniform(0.0, 0.2, 200)
    mean, lower, upper = paired_bootstrap_ci(better, base)
    assert mean == pytest.approx((better - base).mean())
    assert lower < mean < upper < 0
    assert paired_bootstrap_ci(better, base) == (mean, lower, upper)
    assert paired_bootstrap_ci(base, base) == (0.0, 0.0, 0.0)


def test_bootstrap_interval_covers_the_true_mean() -> None:
    rng = np.random.default_rng(1)
    hits = 0
    for seed in range(200):
        d = rng.normal(0.1, 1.0, 80)
        _, lower, upper = paired_bootstrap_ci(d, np.zeros(80), n_samples=400, seed=seed)
        hits += lower <= 0.1 <= upper
    assert 0.88 <= hits / 200 <= 0.99


def test_cluster_bootstrap_is_wider_on_clustered_errors() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 25)
    d = rng.normal(0, 1, 20)[groups] + rng.normal(0, 0.1, 500)
    zero = np.zeros(500)
    _, low, high = paired_bootstrap_ci(d, zero)
    _, cluster_low, cluster_high = paired_bootstrap_ci(d, zero, groups=groups)
    assert cluster_high - cluster_low > 3 * (high - low)
    # One row per cluster is the plain row bootstrap.
    assert paired_bootstrap_ci(d, zero, groups=np.arange(500)) == paired_bootstrap_ci(d, zero)


def test_wilcoxon() -> None:
    assert wilcoxon_test([0.5, 0.2], [0.5, 0.2]) == 1.0
    assert wilcoxon_test([0.1 + 0.2], [0.3]) == 1.0  # float noise only
    # Six differences of one sign: the exact two-sided p-value is 2 / 2^6.
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert wilcoxon_test(np.zeros(6), a) == pytest.approx(2 / 64)
    with pytest.raises(ValueError, match="same length"):
        wilcoxon_test([0.1], [0.1, 0.2])


# --- Slices ------------------------------------------------------------------------------------


@pytest.fixture
def predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": list("abcde"),
            "overall": [6.5, 9.0, 8.0, 8.5, 7.0],
            "raw": [7.0, 8.0, 8.0, 8.0, 7.5],
            "rounded": [7.0, 8.0, 8.0, 8.0, 7.5],
            "lower": [6.0, 7.0, 7.0, 7.0, 7.2],
            "upper": [8.0, 8.5, 9.0, 9.0, 8.0],
            "task_type": ["task1", "task1", "task2", "task2", "task2"],
            "word_count": [239, 170, 172, 229, 188],
            "group": [0, 1, 1, 2, 3],
        },
        index=[9, 3, 5, 1, 7],
    )


def test_slices_on_five_rows(predictions) -> None:
    table = slice_metrics(predictions, min_size=3)
    assert tuple(table.columns) == SLICE_COLUMNS
    assert (table.groupby("slice_type")["n"].sum() == 5).all()
    assert (table["small"] == (table["n"] < 3)).all()
    rows = table.set_index(["slice_type", "slice"])
    task1 = rows.loc[("task_type", "task1")]
    assert (task1["n"], task1["mae"], task1["bias"], task1["coverage"]) == (2, 0.75, -0.25, 0.5)
    assert rows.loc[("band_range", "mid"), "n"] == 2
    assert ("band_range", "low") not in rows.index
    assert rows.loc[("prompt_cluster", "1"), "n"] == 2
    lengths = table.loc[table["slice_type"] == "word_count", "slice"].tolist()
    assert lengths[0] == "Q1 (170-172 words)" and lengths[-1] == "Q4 (239-239 words)"


def test_slices_with_ties_one_row_and_no_intervals(predictions) -> None:
    tied = slice_metrics(predictions.assign(word_count=200))
    assert tied.loc[tied["slice_type"] == "word_count", "n"].tolist() == [5]
    single = slice_metrics(predictions[:1].drop(columns=["lower", "upper"]))
    assert single["n"].eq(1).all() and single["coverage"].isna().all()
    assert single["small"].all()
    with pytest.raises(ValueError, match="word_count"):
        slice_metrics(predictions.drop(columns="word_count"))
