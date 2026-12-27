"""Phase 4 tests. Remove the skip marker when starting the phase."""

import pytest

todo = pytest.mark.skip(reason="TODO(Phase 4)")


@todo
def test_half_up_ties() -> None:
    raise NotImplementedError("TODO(Phase 4): 6.25 to 6.5 and 6.75 to 7.0 and clipping")


@todo
def test_simplex_weights() -> None:
    raise NotImplementedError("TODO(Phase 4): non-negative and sum to one")


@todo
def test_interval_bounds() -> None:
    raise NotImplementedError("TODO(Phase 4): ordered and inside 1 to 9")


@todo
def test_coverage_on_synthetic() -> None:
    raise NotImplementedError("TODO(Phase 4): exchangeable data with tolerance")
