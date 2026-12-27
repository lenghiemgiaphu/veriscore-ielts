"""Phase 2 tests. Remove the skip marker when starting the phase."""

import pytest

todo = pytest.mark.skip(reason="TODO(Phase 2)")


@todo
def test_legacy_counts() -> None:
    raise NotImplementedError("TODO(Phase 2): 22 base and 176 interaction columns")


@todo
def test_smog_short_text_nonzero() -> None:
    raise NotImplementedError("TODO(Phase 2): fewer than 30 sentences")


@todo
def test_features_finite_on_edge_text() -> None:
    raise NotImplementedError("TODO(Phase 2): empty and one-word input")


@todo
def test_hallucinated_number_flagged() -> None:
    raise NotImplementedError("TODO(Phase 2): unsupported value lowers precision")


@todo
def test_selector_ignores_validation() -> None:
    raise NotImplementedError("TODO(Phase 2): fit state unchanged by transform data")
