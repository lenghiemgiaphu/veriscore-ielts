"""Phase 4 tests. Remove the skip marker when starting the phase."""

import pytest

todo = pytest.mark.skip(reason="TODO(Phase 4)")


@todo
def test_preprocessing_fit_on_train_only() -> None:
    raise NotImplementedError("TODO(Phase 4): spy on fit row ids")


@todo
def test_nested_blend_excludes_scored_fold() -> None:
    raise NotImplementedError("TODO(Phase 4): corrupt fold targets; its predictions hold")


@todo
def test_meta_feature_is_oof() -> None:
    raise NotImplementedError("TODO(Phase 4): no row predicted by a model that saw it")
