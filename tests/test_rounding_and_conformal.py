"""Phase 4 tests: rounding, simplex blending and conformal intervals."""

import math
import pickle
from itertools import product

import numpy as np
import pytest

from veriscore.calibration.conformal import CVPlusConformal, cross_conformal_intervals
from veriscore.calibration.ensemble import fit_simplex_weights, nested_blend
from veriscore.calibration.rounding import (
    HALF_UP_THRESHOLDS,
    OptRounder,
    nested_round,
    round_half_up_band,
)
from veriscore.data.ingest import load_dataset


def mae(a, b) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).mean())


# --- Rounding ----------------------------------------------------------------------------------


def test_half_up_ties() -> None:
    values = np.array([6.25, 6.75, 6.2499, 6.74, 1.25, 8.75, -3.0, 0.4, 9.6])
    expected = [6.5, 7.0, 6.0, 6.5, 1.5, 9.0, 1.0, 1.0, 9.0]
    np.testing.assert_array_equal(round_half_up_band(values), expected)


def test_untouched_thresholds_equal_half_up() -> None:
    bands = np.arange(1, 9.5, 0.5)
    rounder = OptRounder().fit(bands, bands)
    np.testing.assert_array_equal(rounder.thresholds_, HALF_UP_THRESHOLDS)
    grid = np.linspace(0, 10, 2001)
    np.testing.assert_array_equal(rounder.predict(grid), round_half_up_band(grid))


def test_opt_rounder_recovers_a_shifted_scale() -> None:
    rng = np.random.default_rng(0)
    raw = rng.uniform(4, 8, 2000)
    y = round_half_up_band(raw + 0.15)
    rounder = OptRounder().fit(raw, y)
    assert mae(rounder.predict(raw), y) < 0.005 < mae(round_half_up_band(raw), y)
    # The threshold between 6.0 and 6.5 moves from 6.25 to 6.10.
    assert rounder.thresholds_[10] == pytest.approx(6.10, abs=0.02)
    # Bands 1 to 3 never occur, so their thresholds stay.
    np.testing.assert_array_equal(rounder.thresholds_[:4], HALF_UP_THRESHOLDS[:4])


@pytest.mark.parametrize("seed", range(20))
def test_opt_rounder_is_ordered_and_never_worse(seed) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    y = rng.choice([1.0, 5.0, 5.5, 8.0, 9.0], n)
    raw = y + rng.normal(0, 1.5, n)
    if seed % 2:
        raw = np.round(raw, 1)  # repeated values
    rounder = OptRounder().fit(raw, y)
    assert rounder.thresholds_.shape == (16,)
    assert (np.diff(rounder.thresholds_) >= 0).all()
    assert mae(rounder.predict(raw), y) <= mae(round_half_up_band(raw), y) + 1e-12
    assert np.isin(rounder.predict(rng.uniform(-5, 15, 100)), np.arange(1, 9.5, 0.5)).all()


def test_nested_thresholds_ignore_the_scored_fold() -> None:
    rng = np.random.default_rng(1)
    folds = np.arange(300) % 3
    raw = rng.uniform(4, 8, 300)
    y = round_half_up_band(raw + 0.2)
    before = nested_round(raw, y, folds)
    assert mae(before, y) < mae(round_half_up_band(raw), y)
    corrupted = np.where(folds == 1, 1.0, y)
    after = nested_round(raw, corrupted, folds)
    np.testing.assert_array_equal(after[folds == 1], before[folds == 1])
    assert not np.array_equal(after[folds != 1], before[folds != 1])


# --- Blending ----------------------------------------------------------------------------------


@pytest.fixture
def models():
    """Three models: noisy, noisier and biased."""
    rng = np.random.default_rng(0)
    y = rng.choice(np.arange(4, 9, 0.5), 400)
    predictions = np.column_stack(
        [y + rng.normal(0, 0.4, 400), y + rng.normal(0, 0.6, 400), y + 1 + rng.normal(0, 0.4, 400)]
    )
    return predictions, y, np.arange(400) % 5


@pytest.mark.parametrize("objective", ["mae", "mae_qwk"])
def test_simplex_weights(models, objective) -> None:
    predictions, y, _ = models
    weights = fit_simplex_weights(predictions, y, objective=objective)
    assert (weights >= 0).all() and weights.sum() == pytest.approx(1)
    assert weights[0] > weights[1] > weights[2]
    np.testing.assert_array_equal(
        weights, fit_simplex_weights(predictions, y, objective=objective)
    )


def test_weights_are_close_to_the_grid_optimum(models) -> None:
    predictions, y, _ = models
    grid = [(a, b, 100 - a - b) for a, b in product(range(101), repeat=2) if a + b <= 100]
    best = min(mae(predictions @ (np.array(w) / 100), y) for w in grid)
    assert mae(predictions @ fit_simplex_weights(predictions, y), y) <= best + 2e-4


@pytest.mark.parametrize("seed", range(10))
def test_never_worse_than_single_models_or_uniform(seed) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 40)), int(rng.integers(1, 7))
    y = rng.choice(np.arange(1, 9.5, 0.5), n)
    predictions = y[:, None] + rng.normal(0, rng.uniform(0.1, 2, m), (n, m))
    predictions[:, 0] = 6.0  # a constant model
    blended = mae(predictions @ fit_simplex_weights(predictions, y), y)
    reference = [mae(p, y) for p in predictions.T] + [mae(predictions.mean(axis=1), y)]
    assert blended <= min(reference) + 1e-9


def test_nested_weights_ignore_the_scored_fold(models) -> None:
    predictions, y, folds = models
    blended, weights = nested_blend(predictions, y, folds)
    assert weights.shape == (5, 3)
    np.testing.assert_allclose(blended[folds == 2], predictions[folds == 2] @ weights[2])
    corrupted = np.where(folds == 2, 1.0, y)
    after, new_weights = nested_blend(predictions, corrupted, folds)
    np.testing.assert_array_equal(new_weights[2], weights[2])
    np.testing.assert_array_equal(after[folds == 2], blended[folds == 2])
    assert not np.allclose(new_weights[0], weights[0])


def test_few_rows_fall_back_to_uniform_weights_and_half_up() -> None:
    predictions = np.array([[6.0, 7.0], [5.0, 6.0], [8.0, 8.5], [7.0, 7.2], [6.4, 6.0]])
    y, folds = np.array([6.0, 5.0, 8.0, 7.0, 6.5]), np.array([0, 1, 0, 1, 0])
    blended, weights = nested_blend(predictions, y, folds)
    np.testing.assert_array_equal(weights, np.full((2, 2), 0.5))
    np.testing.assert_allclose(blended, predictions.mean(axis=1))
    np.testing.assert_array_equal(nested_round(blended, y, folds), round_half_up_band(blended))
    with pytest.raises(ValueError, match="finite"):
        fit_simplex_weights(np.full((3, 2), np.nan), np.ones(3))


# --- Conformal ---------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [9, 23, 29, 30])
@pytest.mark.parametrize("adaptive", [True, False])
def test_order_statistics_by_brute_force(n, adaptive) -> None:
    rng = np.random.default_rng(n)
    labels = np.array([3, 7, 9])  # fold labels need not start at 0
    folds = labels[rng.permutation(np.arange(n) % 3)]
    oof, scale = rng.uniform(4, 6, n), rng.uniform(0.2, 1, n)
    y = oof + rng.normal(0, 0.3, n)
    test, test_scale = rng.uniform(4, 6, (4, 3)), rng.uniform(0.2, 1, (4, 3))
    alpha = 0.1
    model = CVPlusConformal(alpha, adaptive).fit(oof, y, folds, scale)
    got = pickle.loads(pickle.dumps(model)).predict(test, test_scale)
    # Integer arithmetic, so the expected ranks carry no float error.
    low_rank, high_rank = (n + 1) // 10, math.ceil(9 * (n + 1) / 10)
    for row in range(4):
        lows, highs = [], []
        for i in range(n):
            k = int(np.flatnonzero(labels == folds[i])[0])
            score = abs(y[i] - oof[i]) / (scale[i] if adaptive else 1)
            margin = score * (test_scale[row, k] if adaptive else 1)
            lows.append(test[row, k] - margin)
            highs.append(test[row, k] + margin)
        assert got.lower[row] == pytest.approx(max(1.0, sorted(lows)[low_rank - 1]))
        assert got.upper[row] == pytest.approx(min(9.0, sorted(highs)[high_rank - 1]))


def test_interval_bounds() -> None:
    rng = np.random.default_rng(0)
    y, folds = rng.uniform(1, 9, 60), np.arange(60) % 3
    oof = np.clip(y + rng.normal(0, 2, 60), 1, 9)
    scales = rng.choice([0.0, 0.5, 3.0], 60)  # zero disagreement is floored, not divided by
    test = rng.uniform(0, 10, (50, 3))
    served = CVPlusConformal(0.1).fit(oof, y, folds, scales).predict(test, np.zeros((50, 3)))
    for result in (served, cross_conformal_intervals(oof, y, folds, scales, 0.1, True)):
        assert np.isfinite(result.lower).all() and np.isfinite(result.upper).all()
        assert ((result.lower >= 1) & (result.upper <= 9)).all()
        assert (result.lower <= result.upper).all()


def test_small_samples_give_the_whole_scale() -> None:
    oof, y, folds = np.full(5, 6.0), np.full(5, 6.5), np.array([0, 1, 0, 1, 0])
    result = CVPlusConformal(0.1).fit(oof, y, folds, np.ones(5)).predict(
        np.full((2, 2), 6.0), np.ones((2, 2))
    )
    crossed = cross_conformal_intervals(oof, y, folds, np.ones(5), 0.1, True)
    for intervals in (result, crossed):
        assert set(intervals.lower) == {1.0} and set(intervals.upper) == {9.0}
    # Nine rows are the smallest sample for which a 90% bound exists.
    folds = np.arange(9) % 3
    nine = CVPlusConformal(0.1, False).fit(np.full(9, 6.0), np.full(9, 6.5), folds, np.ones(9))
    bounds = nine.predict(np.full((1, 3), 6.0), np.ones((1, 3)))
    assert (bounds.lower[0], bounds.upper[0]) == (5.5, 6.5)


def linear_folds(rng, n, n_test, k=5):
    """Fold models are least-squares fits, so the calibration residuals are truly out-of-fold."""
    x = np.column_stack([np.ones(n + n_test), rng.normal(size=(n + n_test, 3))])
    y = 5 + x[:, 1:] @ [0.3, -0.2, 0.1] + rng.normal(0, 0.4, n + n_test)
    folds = rng.permutation(np.arange(n) % k)
    train_x, train_y = x[:n], y[:n]
    oof, test = np.empty(n), np.empty((n_test, k))
    for fold in range(k):
        inside = folds == fold
        coefficients = np.linalg.lstsq(train_x[~inside], train_y[~inside], rcond=None)[0]
        oof[inside] = train_x[inside] @ coefficients
        test[:, fold] = x[n:] @ coefficients
    return oof, train_y, folds, test, y[n:]


def test_coverage_on_synthetic() -> None:
    # Per draw, coverage varies through the calibration quantile (sd about sqrt(.09/200) = .021)
    # and the sampled rows (at most .021 for 200 rows). Averaged over 150 draws the standard error
    # is below .0025, so .01 is four standard errors around the nominal 90%.
    rng = np.random.default_rng(0)
    served, crossed = [], []
    for _ in range(150):
        oof, y, folds, test, truth = linear_folds(rng, 200, 200)
        a = CVPlusConformal(0.1, False).fit(oof, y, folds, np.ones(200)).predict(
            test, np.ones(test.shape)
        )
        served.append(((a.lower <= truth) & (truth <= a.upper)).mean())
        b = cross_conformal_intervals(oof, y, folds, np.ones(200), 0.1, False)
        crossed.append(((b.lower <= y) & (y <= b.upper)).mean())
    assert np.mean(served) == pytest.approx(0.9, abs=0.01)
    assert np.mean(crossed) == pytest.approx(0.9, abs=0.01)
    assert np.mean(served) > 0.8  # the worst-case CV+ guarantee


def test_adaptive_intervals_follow_the_noise() -> None:
    rng = np.random.default_rng(0)
    n = 2000
    noise = rng.choice([0.1, 0.6], n)
    oof, folds = rng.uniform(4, 6, n), np.arange(n) % 5
    y = oof + rng.normal(0, noise)
    quiet, loud = noise == 0.1, noise == 0.6

    def summary(adaptive):
        r = cross_conformal_intervals(oof, y, folds, noise, 0.1, adaptive)
        hit, width = (r.lower <= y) & (y <= r.upper), r.upper - r.lower
        return hit[quiet].mean(), hit[loud].mean(), width[quiet].mean(), width[loud].mean()

    quiet_hit, loud_hit, quiet_width, loud_width = summary(True)
    assert loud_width == pytest.approx(6 * quiet_width, rel=0.05)
    assert abs(quiet_hit - 0.9) < 0.03 and abs(loud_hit - 0.9) < 0.03
    # Constant width over-covers easy rows and under-covers hard ones.
    quiet_hit, loud_hit, *_ = summary(False)
    assert quiet_hit > 0.99 and loud_hit < 0.85

    model = CVPlusConformal(0.1).fit(oof, y, folds, noise)
    result = model.predict(np.full((2, 5), 5.0), np.array([[0.1] * 5, [0.6] * 5]))
    width = result.upper - result.lower
    assert width[1] == pytest.approx(6 * width[0])


def test_intervals_do_not_use_the_scored_fold() -> None:
    rng = np.random.default_rng(3)
    oof, folds = rng.uniform(4, 6, 100), np.arange(100) % 4
    y = oof + rng.normal(0, 0.4, 100)
    before = cross_conformal_intervals(oof, y, folds, np.ones(100), 0.1, True)
    corrupted = np.where(folds == 0, 9.0, y)
    after = cross_conformal_intervals(oof, corrupted, folds, np.ones(100), 0.1, True)
    np.testing.assert_array_equal(after.upper[folds == 0], before.upper[folds == 0])
    assert (after.upper[folds != 0] > before.upper[folds != 0]).all()


def test_invalid_conformal_input() -> None:
    ones = np.ones(4)
    with pytest.raises(RuntimeError, match="not fitted"):
        CVPlusConformal().predict(np.ones((1, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="alpha"):
        CVPlusConformal(alpha=0.6).fit(ones, ones, np.arange(4), ones)
    fitted = CVPlusConformal().fit(ones, ones, np.arange(4), ones)
    with pytest.raises(ValueError, match="4 folds"):
        fitted.predict(np.ones((1, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="scales"):
        CVPlusConformal().fit(ones, ones, np.arange(4), np.full(4, np.nan))


# --- Sample file -------------------------------------------------------------------------------


def test_sample_rows(sample_csv) -> None:
    frame = load_dataset(sample_csv).frame
    y, folds = frame["overall"].to_numpy(), np.arange(5) % 2
    mean = frame[["tr", "cc", "lr", "gra"]].mean(axis=1).to_numpy()
    np.testing.assert_array_equal(round_half_up_band(mean), y)
    blended, _ = nested_blend(np.column_stack([mean, mean + 0.1]), y, folds)
    np.testing.assert_array_equal(nested_round(mean, y, folds), y)
    result = cross_conformal_intervals(blended, y, folds, np.ones(5), 0.1, True)
    assert ((result.lower <= y) & (y <= result.upper)).all()
