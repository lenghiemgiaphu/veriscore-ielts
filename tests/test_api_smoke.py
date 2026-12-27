"""Phase 5 tests. Remove the skip marker when starting the phase."""

import pytest

todo = pytest.mark.skip(reason="TODO(Phase 5)")


@todo
def test_health_reports_tier() -> None:
    raise NotImplementedError("TODO(Phase 5): fallback reason without weights")


@todo
def test_predict_contract() -> None:
    raise NotImplementedError("TODO(Phase 5): response validates against schema")


@todo
def test_batch_limit() -> None:
    raise NotImplementedError("TODO(Phase 5): more than 64 items returns 422")


@todo
def test_metrics_empty_before_run() -> None:
    raise NotImplementedError("TODO(Phase 5): available is false")
