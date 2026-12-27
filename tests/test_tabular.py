"""Phase 4 tests: tabular learners, the nested meta-feature and fold preprocessing."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from veriscore.config import load_config
from veriscore.data.ingest import load_dataset
from veriscore.data.splits import make_folds
from veriscore.features.build import build_features
from veriscore.models import tabular
from veriscore.models.tabular import (
    META_FEATURE,
    fit_oof,
    lgb_expected_value_oof,
    prepare_folds,
)

POINT = [
    "xgboost_mae", "lightgbm_mae", "lightgbm_multiclass", "catboost_mae", "ridge", "elasticnet",
    "ordinal_mlp",
]
QUANTILE = ["xgboost_quantile", "lightgbm_quantile"]
N = 180
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "sample_essays.csv"


@pytest.fixture(scope="module")
def config():
    config = load_config(ROOT / "configs" / "smoke_cpu.yaml")
    config.tabular.n_estimators = 40
    config.tabular.learning_rate = 0.1
    config.tabular.early_stopping_rounds = 10
    return config


@pytest.fixture(scope="module")
def data():
    """Bands driven by two of six features."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(N, 6)), columns=list("abcdef"))
    x.loc[::17, "c"] = np.nan
    signal = 6.5 + 1.2 * x["a"] - 0.8 * x["b"] + rng.normal(scale=0.2, size=N)
    y = np.clip(np.round(2 * signal) / 2, 4, 9).to_numpy()
    frame = pd.DataFrame(
        {
            "id": [f"r{i:03d}" for i in range(N)],
            "prompt": [f"{'abcdefghijklmnopqr'[i % 18] * 9} question" for i in range(N)],
            "overall": y,
        }
    )
    return x, y, make_folds(frame, "A", n_splits=3), make_folds(frame, "B", n_splits=3)


@pytest.fixture(scope="module")
def prepared(data, config):
    x, y, folds, _ = data
    return prepare_folds(x, y, folds, config, "A")


@pytest.fixture(scope="module")
def fitted(prepared, data, config):
    """Fitted on first use, so a library that cannot load fails only its own tests."""

    class Lazy(dict):
        def __missing__(self, name):
            self[name] = fit_oof(name, prepared, data[1], config)
            return self[name]

    return Lazy()


# --- Learning ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", POINT)
def test_beats_the_mean(fitted, data, name) -> None:
    y = data[1]
    predictions = fitted[name].predictions
    assert predictions.shape == (N,)
    assert ((predictions >= 1) & (predictions <= 9)).all()
    assert np.abs(predictions - y).mean() < 0.55 * np.abs(y - y.mean()).mean()


@pytest.mark.parametrize("name", QUANTILE)
def test_quantiles_are_ordered_and_informative(fitted, data, name) -> None:
    y, q = data[1], fitted[name].predictions
    assert q.shape == (N, 3)
    assert (np.diff(q, axis=1) >= 0).all()
    assert ((q >= 1) & (q <= 9)).all()
    assert np.abs(q[:, 1] - y).mean() < 0.6 * np.abs(y - y.mean()).mean()
    assert (y < q[:, 0]).mean() < 0.35 and (y > q[:, 2]).mean() < 0.35


def test_meta_feature_is_informative_and_used(prepared, data) -> None:
    y = data[1]
    for part in prepared:
        assert META_FEATURE in part.x_valid
        for table, truth in ((part.x_train, part.y_train), (part.x_valid, y[part.valid_rows])):
            assert np.corrcoef(table[META_FEATURE], truth)[0, 1] > 0.7


# --- Leakage -----------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["A", "B"])
def clean_and_corrupted(request, data, config):
    """Fold 0 prepared twice: with the real labels, and with its own labels overwritten."""
    x, y, *both = data
    folds = both[request.param == "B"]
    small = config.model_copy(deep=True)
    small.tabular.n_estimators = 15
    held_out = (folds["fold"] == 0).to_numpy()
    targets = (y, np.where(held_out, 1.0, y))
    parts = [prepare_folds(x, target, folds, small, request.param)[0] for target in targets]
    return parts, small


def test_scored_labels_do_not_reach_the_features(clean_and_corrupted) -> None:
    (clean, corrupted), _ = clean_and_corrupted
    pd.testing.assert_frame_equal(clean.x_train, corrupted.x_train)
    pd.testing.assert_frame_equal(clean.x_valid, corrupted.x_valid)
    np.testing.assert_array_equal(clean.selection_rows, corrupted.selection_rows)


@pytest.mark.parametrize("name", POINT + QUANTILE)
def test_scored_labels_do_not_reach_the_predictions(clean_and_corrupted, name) -> None:
    parts, small = clean_and_corrupted
    a, b = (
        tabular._fit(
            name, part.x_train.to_numpy(), part.y_train, part.split, small.tabular, small.seed
        ).predict(part.x_valid.to_numpy())
        for part in parts
    )
    np.testing.assert_array_equal(a, b)


def test_every_model_is_fitted_without_the_rows_it_scores(data, config, monkeypatch) -> None:
    """Record the rows behind each classifier through a feature that holds the row number."""
    x, y, folds, _ = data
    x = x.assign(row=np.arange(N, dtype=float))
    fits: list[set[int]] = []
    scored: list[tuple[set[int], set[int]]] = []
    original_fit, original_predict = tabular._fit_bagged, tabular._BaggedClassifier.predict

    def spy_fit(x_fit, *args):
        model = original_fit(x_fit, *args)
        fits.append(set(x_fit["row"].astype(int)))
        rows_of[id(model)] = fits[-1]
        alive.append(model)
        return model

    def spy_predict(self, x_new):
        scored.append((rows_of[id(self)], set(x_new["row"].astype(int))))
        return original_predict(self, x_new)

    rows_of: dict[int, set[int]] = {}
    alive: list[object] = []
    monkeypatch.setattr(tabular, "_fit_bagged", spy_fit)
    monkeypatch.setattr(tabular._BaggedClassifier, "predict", spy_predict)
    small = config.model_copy(deep=True)
    small.tabular.n_estimators = 3
    parts = prepare_folds(x, y, folds, small, "A")

    assert len(fits) == 3 * (2 + 1)  # two inner folds and one full model per outer fold
    assert all(not seen & new for seen, new in scored)
    for k, part in enumerate(parts):
        outer = set(part.valid_rows.tolist())
        assert all(not rows & outer for rows in fits[3 * k : 3 * k + 3])


def test_selection_rows(prepared, data, config) -> None:
    for part in prepared:
        assert not set(part.fit_rows) & set(part.selection_rows)
        assert len(part.fit_rows) + len(part.selection_rows) == len(part.train_rows)
    x, y, _, folds = data
    groups = folds["group"].to_numpy()
    for part in prepare_folds(x, y, folds, config, "B"):
        inside = groups[part.train_rows]
        assert not set(inside[part.fit_rows]) & set(inside[part.selection_rows])


# --- Prediction --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", POINT + QUANTILE)
def test_new_rows_round_trip_and_batching(fitted, prepared, data, name, tmp_path) -> None:
    x = data[0]
    part, model = prepared[1], fitted[name].models[1]
    joblib.dump((part.preprocessor, model), tmp_path / "m.joblib")
    preprocessor, loaded = joblib.load(tmp_path / "m.joblib")
    rows = part.valid_rows[:6]
    batch = loaded.predict(preprocessor.transform(x.iloc[rows]))
    np.testing.assert_allclose(batch, fitted[name].predictions[rows], atol=1e-6)
    single = [loaded.predict(preprocessor.transform(x.iloc[[row]]))[0] for row in rows]
    np.testing.assert_allclose(single, batch, atol=1e-5)


def test_untransformed_features_are_rejected(fitted, data) -> None:
    with pytest.raises(ValueError, match="transform"):
        fitted["ridge"].models[0].predict(data[0])


@pytest.fixture(scope="module")
def prepared_again(data, config):
    x, y, folds, _ = data
    return prepare_folds(x, y, folds, config, "A")


@pytest.mark.parametrize("name", ["lightgbm_mae", "xgboost_mae", "catboost_mae", "ordinal_mlp"])
def test_deterministic(fitted, prepared_again, data, config, name) -> None:
    again = fit_oof(name, prepared_again, data[1], config).predictions
    np.testing.assert_array_equal(again, fitted[name].predictions)


# --- Edge cases --------------------------------------------------------------------------------


def test_absent_classes_and_constant_targets() -> None:
    rng = np.random.default_rng(1)
    x = pd.DataFrame({"a": np.r_[rng.normal(0, 0.1, 40), rng.normal(5, 0.1, 40)]})
    y = np.repeat([5.0, 8.0], 40)
    y[3] = 9.0  # present in fold 1 only, so fold 0's scorer has seen it and fold 1's has not
    folds = np.arange(80) % 2
    oof = lgb_expected_value_oof(x, y, folds, seeds=(1,), rounds=40, learning_rate=0.2)
    assert oof[folds == 1].max() <= 8.0
    assert np.abs(oof - np.repeat([5.0, 8.0], 40)).mean() < 0.3
    constant = lgb_expected_value_oof(x, np.full(80, 6.0), folds, seeds=(1,))
    np.testing.assert_array_equal(constant, 6.0)
    with pytest.raises(ValueError, match="two folds"):
        lgb_expected_value_oof(x, y, np.zeros(80), seeds=(1,))


@pytest.fixture(scope="module", params=["A", "B"])
def five_rows(request):
    if not SAMPLE_CSV.exists():
        pytest.skip("data/sample_essays.csv not provided")
    smoke = load_config(ROOT / "configs" / "smoke_cpu.yaml")
    frame = load_dataset(SAMPLE_CSV).frame
    folds = make_folds(frame, request.param, n_splits=2)
    y = frame["overall"].to_numpy()
    features = build_features(frame, smoke.features)
    return prepare_folds(features, y, folds, smoke, request.param), y, smoke


@pytest.mark.parametrize("name", POINT + QUANTILE)
def test_five_row_sample(five_rows, name) -> None:
    prepared, y, smoke = five_rows
    assert all(part.split is None for part in prepared)
    predictions = fit_oof(name, prepared, y, smoke).predictions
    assert np.isfinite(predictions).all()
    assert ((predictions >= 1) & (predictions <= 9)).all()


def test_gpu_setting(monkeypatch) -> None:
    monkeypatch.setattr(tabular, "gbdt_gpu_available", lambda library: False)
    assert tabular._gpu("xgboost", "auto") is False
    with pytest.raises(RuntimeError, match="always"):
        tabular._gpu("xgboost", "always")
    monkeypatch.setattr(tabular, "gbdt_gpu_available", lambda library: True)
    assert tabular._gpu("xgboost", "auto") is True
    assert tabular._gpu("xgboost", "never") is False


def test_input_errors(data, prepared, config) -> None:
    x, y, folds, _ = data
    with pytest.raises(ValueError, match="lengths"):
        prepare_folds(x[1:], y, folds, config, "A")
    with pytest.raises(ValueError, match=META_FEATURE):
        prepare_folds(x.assign(**{META_FEATURE: 1.0}), y, folds, config, "A")
    with pytest.raises(ValueError, match="other targets"):
        fit_oof("ridge", prepared, y[::-1], config)
    with pytest.raises(ValueError, match="unknown"):
        fit_oof("nope", prepared, y, config)
    crossed = config.model_copy(deep=True)
    crossed.tabular.quantiles = [0.95, 0.05]
    with pytest.raises(ValueError, match="ascending"):
        fit_oof("lightgbm_quantile", prepared, y, crossed)
