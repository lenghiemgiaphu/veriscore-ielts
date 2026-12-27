r"""Level-1/2 tabular learners.

The LightGBM meta-feature is the expected band over classes:
:math:`\hat y = \sum_c c \cdot P(c\mid x)`, averaged over seeds.
Every meta-feature used for training rows must itself be out-of-fold.

Nesting for an outer fold ``f``, with :math:`T_f` its training rows:

- ``lgb_cls_pred`` of a row in :math:`T_f` comes from a model fitted on the other inner folds of
  :math:`T_f`; for any other row it comes from models fitted on all of :math:`T_f`.
- Imputation, clipping and column selection are fitted on :math:`T_f`.
- Boosting rounds, epochs and penalties are chosen on rows held out of :math:`T_f`; the learner is
  then fitted again on all of :math:`T_f`.

The labels of the scored fold are read only by the caller that computes the metrics.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

from veriscore.config import ProjectConfig, TabularConfig
from veriscore.data.splits import Track
from veriscore.features.selection import FoldSafeSelector
from veriscore.models.losses import NUM_THRESHOLDS, cumulative_bce, expected_band
from veriscore.models.train_neural import inner_split
from veriscore.utils.hw import gbdt_gpu_available

META_FEATURE = "lgb_cls_pred"
# Below these sizes a held-out selection set, or a classifier with up to 17 classes, is noise.
MIN_ROWS_FOR_SELECTION = 20
MIN_ROWS_FOR_CLASSIFIER = 10

Split = tuple[np.ndarray, np.ndarray]


class Predictor(Protocol):
    def predict(self, x: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ConstantModel:
    """Fallback when the training rows leave nothing to learn."""

    value: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.value)


# --- LightGBM ----------------------------------------------------------------------------------


def _gpu(library: str, setting: str) -> bool:
    if setting == "never":
        return False
    available = gbdt_gpu_available(library)
    if setting == "always" and not available:
        raise RuntimeError(f"use_gpu is 'always' but {library} cannot train on a GPU here")
    return available


def _lgb_params(n_rows: int, learning_rate: float, seed: int, gpu: bool) -> dict[str, Any]:
    params: dict[str, Any] = {
        "learning_rate": learning_rate,
        "num_leaves": 31,
        "min_data_in_leaf": min(20, max(2, n_rows // 10)),
        "feature_fraction": 0.8,
        "seed": seed,
        "verbosity": -1,
    }
    if n_rows >= MIN_ROWS_FOR_SELECTION:
        params |= {"bagging_fraction": 0.8, "bagging_freq": 1}
    if gpu:
        return params | {"device_type": "gpu", "gpu_use_dp": True}
    return params | {"deterministic": True, "force_row_wise": True}


def _lgb_callbacks(patience: int) -> list[Any]:
    import lightgbm as lgb

    return [lgb.early_stopping(patience, verbose=False)]


@dataclass(frozen=True)
class _ExpectedBandModel:
    """Multiclass booster over the bands seen in training. Unseen bands have probability 0."""

    booster: Any
    classes: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.booster.predict(x) @ self.classes


def _fit_lgb_classes(
    x: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    rounds: int,
    held_out: tuple[np.ndarray, np.ndarray] | None = None,
    patience: int = 100,
) -> _ExpectedBandModel | ConstantModel:
    """With ``held_out`` rows, stop early on the MAE of the expected band.

    That metric is defined for held-out bands the training rows do not contain, unlike log loss.
    """
    import lightgbm as lgb

    classes, labels = np.unique(y, return_inverse=True)
    if len(classes) < 2 or len(y) < MIN_ROWS_FOR_CLASSIFIER:
        return ConstantModel(float(np.mean(y)))
    params = params | {"objective": "multiclass", "num_class": len(classes), "metric": "None"}
    data = lgb.Dataset(x, labels, free_raw_data=False)
    if held_out is None:
        return _ExpectedBandModel(lgb.train(params, data, rounds), classes)

    x_out, y_out = held_out

    def mae(probabilities: np.ndarray, _: Any) -> tuple[str, float, bool]:
        return "mae", float(np.abs(probabilities @ classes - y_out).mean()), False

    booster = lgb.train(
        params,
        data,
        rounds,
        # The labels are placeholders: the metric above uses the bands themselves.
        valid_sets=[lgb.Dataset(x_out, np.zeros(len(x_out)), reference=data)],
        feval=mae,
        callbacks=_lgb_callbacks(patience),
    )
    return _ExpectedBandModel(booster, classes)


def _best_rounds(booster: Any, default: int) -> int:
    return max(1, booster.best_iteration or default)


# --- Meta-feature and preprocessing ------------------------------------------------------------


@dataclass(frozen=True)
class _BaggedClassifier:
    """Mean expected band over seeds."""

    columns: list[str]
    models: list[Predictor]

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        absent = [name for name in self.columns if name not in x]
        if absent:
            raise ValueError(f"missing feature column(s): {absent}")
        values = x[self.columns].to_numpy(dtype=float)
        return np.mean([model.predict(values) for model in self.models], axis=0)


def _fit_bagged(
    x: pd.DataFrame,
    y: np.ndarray,
    seeds: Sequence[int],
    rounds: int,
    learning_rate: float,
    gpu: bool,
) -> _BaggedClassifier:
    values = x.to_numpy(dtype=float)
    models = [
        _fit_lgb_classes(values, y, _lgb_params(len(y), learning_rate, seed, gpu), rounds)
        for seed in seeds
    ]
    return _BaggedClassifier(list(x.columns), models)


def lgb_expected_value_oof(
    x: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    seeds: Sequence[int] = (42, 2024, 777),
    *,
    rounds: int = 200,
    learning_rate: float = 0.05,
    gpu: bool = False,
) -> np.ndarray:
    """Out-of-fold `lgb_cls_pred`: each row is scored by models fitted on the other folds.

    Missing values are passed to LightGBM as they are, so no imputer has to be fitted first.
    """
    y, folds = np.asarray(y, dtype=float), np.asarray(folds)
    if len(np.unique(folds)) < 2:
        raise ValueError("out-of-fold predictions need at least two folds")
    result = np.empty(len(y))
    for fold in np.unique(folds):
        held_out = folds == fold
        model = _fit_bagged(x[~held_out], y[~held_out], seeds, rounds, learning_rate, gpu)
        result[held_out] = model.predict(x[held_out])
    return result


@dataclass(frozen=True)
class FoldPreprocessor:
    """Adds `lgb_cls_pred`, then imputes, clips and selects columns. Fitted on one training fold."""

    meta: _BaggedClassifier
    selector: FoldSafeSelector

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """For rows outside the training fold. Training rows need the values in ``x_train``."""
        return self.selector.transform(x.assign(**{META_FEATURE: self.meta.predict(x)}))


@dataclass(frozen=True)
class PreparedFold:
    fold: int
    train_rows: np.ndarray  # positions in the full table
    valid_rows: np.ndarray
    x_train: pd.DataFrame  # transformed; `lgb_cls_pred` is inner out-of-fold here
    x_valid: pd.DataFrame  # transformed
    y_train: np.ndarray
    fit_rows: np.ndarray | None  # positions inside the training fold
    selection_rows: np.ndarray | None
    preprocessor: FoldPreprocessor

    @property
    def split(self) -> Split | None:
        if self.fit_rows is None or self.selection_rows is None:
            return None
        return self.fit_rows, self.selection_rows


def _inner_folds(
    ids: np.ndarray, folds: np.ndarray, groups: np.ndarray, track: Track, seed: int
) -> np.ndarray | None:
    """Fold IDs inside a training fold: the remaining CV folds.

    With two outer folds only one remains, and it is halved, keeping prompt clusters whole on
    Track B. None if that is impossible.
    """
    if len(np.unique(folds)) > 1:
        return folds
    order = np.argsort(ids.astype(str), kind="stable")
    units = groups if track == "B" else np.arange(len(ids))
    shuffled = np.random.default_rng(seed).permutation(pd.unique(units[order]))
    if len(shuffled) < 2:
        return None
    half = {unit: position % 2 for position, unit in enumerate(shuffled.tolist())}
    return np.array([half[unit] for unit in units.tolist()])


def _selection_split(
    ids: np.ndarray, y: np.ndarray, groups: np.ndarray, track: Track, config: ProjectConfig,
    fold: int,
) -> Split | None:
    if len(y) < MIN_ROWS_FOR_SELECTION or (track == "B" and len(np.unique(groups)) < 2):
        return None
    return inner_split(
        ids.tolist(), y, groups, track, config.neural.inner_val_fraction, config.seed + fold
    )


def prepare_folds(
    x: pd.DataFrame, y: np.ndarray, folds: pd.DataFrame, config: ProjectConfig, track: Track
) -> list[PreparedFold]:
    """Fit the preprocessing of every outer fold. All learners share the result.

    ``folds`` comes from ``load_or_create_folds`` and must have the row order of ``x``.
    """
    y = np.asarray(y, dtype=float)
    if not len(x) == len(y) == len(folds):
        raise ValueError("features, targets and folds have different lengths")
    if not np.isfinite(y).all():
        raise ValueError("targets must be finite")
    if META_FEATURE in x:
        raise ValueError(f"{META_FEATURE} is computed here and must not be an input column")
    settings = config.tabular
    gpu = _gpu("lightgbm", settings.use_gpu)
    ids = folds["id"].to_numpy(dtype=str)
    fold_of, groups = folds["fold"].to_numpy(), folds["group"].to_numpy()

    prepared = []
    for fold in np.unique(fold_of).tolist():
        train, valid = np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)
        x_raw, y_train = x.iloc[train], y[train]
        split = _selection_split(ids[train], y_train, groups[train], track, config, fold)
        rounds = settings.n_estimators
        if split is not None:
            # One choice of rounds per outer fold, shared by its inner models and seeds.
            values, (fit, held) = x_raw.to_numpy(dtype=float), split
            probe = _fit_lgb_classes(
                values[fit],
                y_train[fit],
                _lgb_params(len(fit), settings.learning_rate, settings.lgb_meta_seeds[0], gpu),
                rounds,
                (values[held], y_train[held]),
                settings.early_stopping_rounds,
            )
            if isinstance(probe, _ExpectedBandModel):
                rounds = _best_rounds(probe.booster, rounds)

        inner = _inner_folds(ids[train], fold_of[train], groups[train], track, config.seed + fold)
        if inner is None:
            meta_train = np.full(len(train), y_train.mean())
        else:
            meta_train = lgb_expected_value_oof(
                x_raw, y_train, inner, settings.lgb_meta_seeds,
                rounds=rounds, learning_rate=settings.learning_rate, gpu=gpu,
            )
        meta = _fit_bagged(
            x_raw, y_train, settings.lgb_meta_seeds, rounds, settings.learning_rate, gpu
        )
        selector = FoldSafeSelector(
            config.features.variance_threshold,
            config.features.clip_quantiles,
            config.features.collinearity_threshold,
        )
        x_train = selector.fit_transform(x_raw.assign(**{META_FEATURE: meta_train}))
        preprocessor = FoldPreprocessor(meta, selector)
        prepared.append(
            PreparedFold(
                fold=int(fold),
                train_rows=train,
                valid_rows=valid,
                x_train=x_train,
                x_valid=preprocessor.transform(x.iloc[valid]),
                y_train=y_train,
                fit_rows=None if split is None else split[0],
                selection_rows=None if split is None else split[1],
                preprocessor=preprocessor,
            )
        )
    return prepared


# --- Learners ----------------------------------------------------------------------------------
# Each fitter takes the training fold and an optional (fit, selection) split of it.


def _refit(
    train: Callable[..., tuple[Any, int]],
    x: np.ndarray,
    y: np.ndarray,
    split: Split | None,
    rounds: int,
) -> Any:
    """Choose the number of rounds on the selection rows, then train on every row."""
    if split is not None:
        fit, held = split
        _, rounds = train(x[fit], y[fit], rounds, (x[held], y[held]))
    return train(x, y, rounds, None)[0]


@dataclass(frozen=True)
class _Stacked:
    """One model per quantile."""

    models: list[Predictor]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([model.predict(x) for model in self.models])


@dataclass(frozen=True)
class _XGBModel:
    booster: Any

    def predict(self, x: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        return self.booster.predict(xgb.DMatrix(x)).astype(float)


def _fit_xgboost(
    x: np.ndarray, y: np.ndarray, split: Split | None, settings: TabularConfig, seed: int,
    objective: dict[str, Any],
) -> _XGBModel:
    import xgboost as xgb

    params = {
        "tree_method": "hist",
        "device": "cuda" if _gpu("xgboost", settings.use_gpu) else "cpu",
        "max_depth": 6,
        "learning_rate": settings.learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": seed,
        "verbosity": 0,
        **objective,
    }

    def train(x_fit, y_fit, rounds, held_out):
        options: dict[str, Any] = {}
        if held_out is not None:
            options = {
                "evals": [(xgb.DMatrix(held_out[0], held_out[1]), "selection")],
                "early_stopping_rounds": settings.early_stopping_rounds,
                "verbose_eval": False,
            }
        booster = xgb.train(params, xgb.DMatrix(x_fit, y_fit), rounds, **options)
        return booster, rounds if held_out is None else booster.best_iteration + 1

    booster = _refit(train, x, y, split, settings.n_estimators)
    # Prediction is cheap, and a model trained on a GPU must also load on a CPU-only server.
    booster.set_param({"device": "cpu"})
    return _XGBModel(booster)


def _fit_lightgbm(
    x: np.ndarray, y: np.ndarray, split: Split | None, settings: TabularConfig, seed: int,
    objective: dict[str, Any],
) -> Any:
    import lightgbm as lgb

    gpu = _gpu("lightgbm", settings.use_gpu)

    def train(x_fit, y_fit, rounds, held_out):
        params = _lgb_params(len(y_fit), settings.learning_rate, seed, gpu) | objective
        data = lgb.Dataset(x_fit, y_fit)
        if held_out is None:
            return lgb.train(params, data, rounds), rounds
        booster = lgb.train(
            params,
            data,
            rounds,
            valid_sets=[lgb.Dataset(*held_out, reference=data)],
            callbacks=_lgb_callbacks(settings.early_stopping_rounds),
        )
        return booster, _best_rounds(booster, rounds)

    return _refit(train, x, y, split, settings.n_estimators)


def _fit_lightgbm_multiclass(
    x: np.ndarray, y: np.ndarray, split: Split | None, settings: TabularConfig, seed: int
) -> Predictor:
    gpu = _gpu("lightgbm", settings.use_gpu)

    def train(x_fit, y_fit, rounds, held_out):
        params = _lgb_params(len(y_fit), settings.learning_rate, seed, gpu)
        model = _fit_lgb_classes(
            x_fit, y_fit, params, rounds, held_out, settings.early_stopping_rounds
        )
        if held_out is not None and isinstance(model, _ExpectedBandModel):
            rounds = _best_rounds(model.booster, rounds)
        return model, rounds

    return _refit(train, x, y, split, settings.n_estimators)


def _fit_catboost(
    x: np.ndarray, y: np.ndarray, split: Split | None, settings: TabularConfig, seed: int
) -> Any:
    from catboost import CatBoostRegressor

    task = "GPU" if _gpu("catboost", settings.use_gpu) else "CPU"

    def train(x_fit, y_fit, rounds, held_out):
        model = CatBoostRegressor(
            loss_function="MAE",
            depth=6,
            learning_rate=settings.learning_rate,
            iterations=rounds,
            random_seed=seed,
            task_type=task,
            verbose=False,
            allow_writing_files=False,
        )
        if held_out is None:
            return model.fit(x_fit, y_fit), rounds
        model.fit(
            x_fit, y_fit, eval_set=held_out, early_stopping_rounds=settings.early_stopping_rounds
        )
        return model, model.get_best_iteration() + 1

    return _refit(train, x, y, split, settings.n_estimators)


def _fit_linear(
    x: np.ndarray, y: np.ndarray, split: Split | None, make: Callable[[float], Any],
    alphas: np.ndarray, default: float,
) -> Any:
    """Standardized inputs. The penalty with the lowest MAE on the selection rows wins."""
    alpha = default
    if split is not None:
        fit, held = split
        errors = [
            np.abs(
                make_pipeline(StandardScaler(), make(a)).fit(x[fit], y[fit]).predict(x[held])
                - y[held]
            ).mean()
            for a in alphas
        ]
        alpha = float(alphas[int(np.argmin(errors))])
    return make_pipeline(StandardScaler(), make(alpha)).fit(x, y)


class OrdinalMLP(nn.Module):
    """MLP with a 16-threshold cumulative head. Returns logits of shape (N, 16)."""

    def __init__(self, in_features: int, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden // 2, NUM_THRESHOLDS)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.body(x))


@dataclass(frozen=True)
class _MLPModel:
    scaler: StandardScaler
    network: OrdinalMLP

    def predict(self, x: np.ndarray) -> np.ndarray:
        inputs = torch.tensor(self.scaler.transform(x), dtype=torch.float32)
        with torch.no_grad():
            return expected_band(self.network(inputs)).numpy().astype(float)


MLP_EPOCHS, MLP_PATIENCE, MLP_BATCH = 200, 20, 64


@contextmanager
def _single_thread() -> Iterator[None]:
    """On matrices this small, sharing work between threads costs more than it saves."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _fit_ordinal_mlp(
    x: np.ndarray, y: np.ndarray, split: Split | None, seed: int
) -> _MLPModel:
    """Trained on the CPU: the network is tiny and results stay reproducible."""

    def train(x_fit, y_fit, epochs, held_out):
        with torch.random.fork_rng(devices=[]), _single_thread():
            torch.manual_seed(seed)
            scaler = StandardScaler().fit(x_fit)
            inputs = torch.tensor(scaler.transform(x_fit), dtype=torch.float32)
            bands = torch.tensor(y_fit, dtype=torch.float32).unsqueeze(1)
            network = OrdinalMLP(x_fit.shape[1])
            with torch.no_grad():
                # Start from the band distribution instead of 50% at every threshold.
                thresholds = 1.0 + 0.5 * torch.arange(NUM_THRESHOLDS)
                share = ((bands > thresholds).sum(dim=0) + 0.5) / (len(bands) + 1)
                network.head.bias.copy_(torch.logit(share))
                network.head.weight.mul_(0.1)
            optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=0.01)
            best, best_epochs = math.inf, epochs
            for epoch in range(1, epochs + 1):
                network.train()
                for rows in torch.randperm(len(inputs)).split(MLP_BATCH):
                    optimizer.zero_grad()
                    logits = network(inputs[rows]).unsqueeze(1)
                    cumulative_bce(logits, bands[rows]).sum().backward()
                    optimizer.step()
                network.eval()
                if held_out is None:
                    continue
                error = np.abs(_MLPModel(scaler, network).predict(held_out[0]) - held_out[1])
                if error.mean() < best:
                    best, best_epochs = error.mean(), epoch
                elif epoch - best_epochs >= MLP_PATIENCE:
                    break
            return _MLPModel(scaler, network), best_epochs

    return _refit(train, x, y, split, MLP_EPOCHS if split is not None else MLP_EPOCHS // 2)


def _fit(
    name: str, x: np.ndarray, y: np.ndarray, split: Split | None, settings: TabularConfig,
    seed: int,
) -> Predictor:
    if name.endswith("_quantile") and len(np.unique(y)) == 1:
        return _Stacked([ConstantModel(float(y[0]))] * len(settings.quantiles))
    if len(np.unique(y)) == 1:
        return ConstantModel(float(y[0]))
    if name == "xgboost_mae":
        objective = {"objective": "reg:absoluteerror", "eval_metric": "mae"}
        return _fit_xgboost(x, y, split, settings, seed, objective)
    if name == "xgboost_quantile":
        objective = {
            "objective": "reg:quantileerror", "quantile_alpha": np.array(settings.quantiles),
        }
        return _fit_xgboost(x, y, split, settings, seed, objective)
    if name == "lightgbm_mae":
        objective = {"objective": "regression_l1", "metric": "l1"}
        return _fit_lightgbm(x, y, split, settings, seed, objective)
    if name == "lightgbm_quantile":
        return _Stacked(
            [
                _fit_lightgbm(
                    x, y, split, settings, seed,
                    {"objective": "quantile", "alpha": quantile, "metric": "quantile"},
                )
                for quantile in settings.quantiles
            ]
        )
    if name == "lightgbm_multiclass":
        return _fit_lightgbm_multiclass(x, y, split, settings, seed)
    if name == "catboost_mae":
        return _fit_catboost(x, y, split, settings, seed)
    if name == "ridge":
        return _fit_linear(x, y, split, lambda a: Ridge(alpha=a), np.logspace(-1, 4, 11), 10.0)
    if name == "elasticnet":
        return _fit_linear(
            x, y, split, lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20_000),
            np.logspace(-2.5, 0, 6), 0.1,
        )
    if name == "ordinal_mlp":
        return _fit_ordinal_mlp(x, y, split, seed)
    raise ValueError(f"unknown tabular model: {name!r}")


@dataclass(frozen=True)
class FoldModel:
    name: str
    fold: int
    columns: list[str]
    model: Predictor

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Bands in [1, 9]: (N,), or (N, quantiles) in ascending order for quantile models.

        ``x`` is the output of this fold's ``preprocessor.transform``.
        """
        if list(x.columns) != self.columns:
            raise ValueError("columns differ from the training fold; transform the features first")
        raw = np.asarray(self.model.predict(x.to_numpy(dtype=float)), dtype=float)
        if self.name.endswith("_quantile"):
            raw = np.sort(raw.reshape(len(x), -1), axis=1)
        return np.clip(raw, 1.0, 9.0)


@dataclass(frozen=True)
class TabularOOF:
    name: str
    predictions: np.ndarray
    models: list[FoldModel]  # same order as the prepared folds


def fit_oof(
    name: str, prepared: Sequence[PreparedFold], y: np.ndarray, config: ProjectConfig
) -> TabularOOF:
    """Fit one learner per fold and score the held-out rows.

    ``y`` only supplies the number of rows and is checked against the prepared targets.
    """
    settings = config.tabular
    quantiles = settings.quantiles
    is_quantile = name.endswith("_quantile")
    if is_quantile and (
        quantiles != sorted(set(quantiles)) or not all(0 < q < 1 for q in quantiles)
    ):
        raise ValueError("quantiles must be strictly ascending and inside (0, 1)")
    y = np.asarray(y, dtype=float)
    predictions = np.full((len(y), len(quantiles)) if is_quantile else len(y), np.nan)
    models = []
    for part in prepared:
        if not np.array_equal(y[part.train_rows], part.y_train):
            raise ValueError(f"fold {part.fold} was prepared with other targets")
        x_train = part.x_train.to_numpy(dtype=float)
        fitted = _fit(name, x_train, part.y_train, part.split, settings, config.seed)
        model = FoldModel(name, part.fold, list(part.x_train.columns), fitted)
        predictions[part.valid_rows] = model.predict(part.x_valid)
        models.append(model)
    if np.isnan(predictions).any():
        raise ValueError("the prepared folds do not cover every row")
    return TabularOOF(name, predictions, models)
