"""Phase 3 tests. Remove the skip marker when starting the phase."""

import pytest

todo = pytest.mark.skip(reason="TODO(Phase 3)")


@todo
def test_expected_band_bounds() -> None:
    raise NotImplementedError("TODO(Phase 3): extreme logits give 1 and 9")


@todo
def test_monotonicity_zero_when_ordered() -> None:
    raise NotImplementedError("TODO(Phase 3): non-increasing p has no penalty")


@todo
def test_missing_subscores_masked() -> None:
    raise NotImplementedError("TODO(Phase 3): NaN targets give no gradient")


@todo
def test_awp_restores_weights() -> None:
    raise NotImplementedError("TODO(Phase 3): bit-exact restore and eps box")


@todo
def test_modernbert_has_no_token_type_ids() -> None:
    raise NotImplementedError("TODO(Phase 3): tiny random config, no download")
