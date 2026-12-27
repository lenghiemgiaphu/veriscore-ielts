"""Phase 4 tests: nothing about a scored fold may reach the models that score it."""

import numpy as np
import pytest

from veriscore import pipeline
from veriscore.calibration.ensemble import nested_blend
from veriscore.config import load_config
from veriscore.data.ingest import Dataset
from veriscore.data.splits import make_folds
from veriscore.features.selection import FoldSafeSelector
from veriscore.models import tabular


@pytest.fixture
def config(repo_root, tmp_path):
    config = load_config(repo_root / "configs" / "smoke_cpu.yaml")
    config.data.artifacts_dir = tmp_path
    config.cv.n_splits = 3
    config.tabular.n_estimators = 20
    return config


@pytest.fixture
def table(learnable_frame, config):
    return pipeline.feature_table(learnable_frame, config.features, {})


def test_preprocessing_fit_on_train_only(learnable_frame, table, config, monkeypatch) -> None:
    fitted_on = []
    original = FoldSafeSelector.fit

    def spy(self, x, y=None):
        fitted_on.append(set(x.index))
        return original(self, x, y)

    monkeypatch.setattr(FoldSafeSelector, "fit", spy)
    folds = make_folds(learnable_frame, "B", n_splits=3)
    y = learnable_frame["overall"].to_numpy()
    prepared = tabular.prepare_folds(table, y, folds, config, "B")
    assert len(prepared) == 3 and len(fitted_on) >= 3
    held_out = [set(np.flatnonzero(folds["fold"] == part.fold)) for part in prepared]
    for part, rows in zip(prepared, held_out, strict=True):
        assert set(part.valid_rows) == rows
        assert set(part.train_rows) == set(range(60)) - rows
    # Every fit misses at least one whole scored fold.
    assert all(any(not (seen & rows) for rows in held_out) for seen in fitted_on)


def test_nested_blend_excludes_scored_fold() -> None:
    rng = np.random.default_rng(0)
    y = rng.uniform(4, 9, 90)
    folds = np.arange(90) % 3
    predictions = np.column_stack([y + rng.normal(0, s, 90) for s in (0.3, 0.6, 1.0)])
    before, weights = nested_blend(predictions, y, folds)
    corrupted = np.where(folds == 1, 1.0, y)
    after, changed = nested_blend(predictions, corrupted, folds)
    np.testing.assert_array_equal(after[folds == 1], before[folds == 1])
    np.testing.assert_array_equal(changed[1], weights[1])
    assert not np.allclose(changed[0], weights[0])


def test_meta_feature_is_oof(learnable_frame, table, config, monkeypatch) -> None:
    """The training value of ``lgb_cls_pred`` must not come from a model that saw the row."""
    folds = make_folds(learnable_frame, "A", n_splits=3)
    y = learnable_frame["overall"].to_numpy()
    part = tabular.prepare_folds(table, y, folds, config, "A")[0]
    row = int(part.train_rows[0])
    before = part.x_train["lgb_cls_pred"].iloc[0]

    relabeled = y.copy()
    relabeled[row] = 1.0
    again = tabular.prepare_folds(table, relabeled, folds, config, "A")[0]
    assert again.x_train["lgb_cls_pred"].iloc[0] == before
    # The model for new rows is trained on that label, so it does change.
    assert not np.array_equal(
        again.preprocessor.transform(table)["lgb_cls_pred"],
        part.preprocessor.transform(table)["lgb_cls_pred"],
    )


def test_corrupted_fold_labels_never_reach_the_models_that_score_it(
    learnable_frame, config, monkeypatch
) -> None:
    """Covers every base learner. Blend weights, learned thresholds and intervals are fitted on
    rows outside the fold, but those rows were scored by models that saw it (see the pipeline
    docstring), so they are not expected to be bit-identical."""
    folds = make_folds(learnable_frame, "A", n_splits=3)
    monkeypatch.setattr(pipeline, "load_or_create_folds", lambda *args, **kwargs: folds)
    scored = (folds["fold"] == 0).to_numpy()
    results = []
    for corrupt in (False, True):
        frame = learnable_frame.copy()
        if corrupt:
            frame.loc[scored, ["overall", "tr", "cc", "lr", "gra"]] = 1.0
        pipeline.run_track(Dataset(frame, "full_rubric"), config, "A")
        path = config.data.artifacts_dir / "experiments" / "smoke_cpu" / "track_a"
        results.append(pipeline.load_parquet(path / "predictions.parquet"))
    clean, corrupted = results
    columns = [name for name in clean if name.startswith("base_")] + ["tfidf_ridge"]
    assert len(columns) == len(config.tabular.models) + 1
    np.testing.assert_array_equal(clean.loc[scored, columns], corrupted.loc[scored, columns])
    assert not np.array_equal(clean.loc[~scored, columns], corrupted.loc[~scored, columns])
