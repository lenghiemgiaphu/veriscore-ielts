"""Phase 3 tests: ordinal losses, multi-task weighting and adversarial weight perturbation."""

import copy
import math

import numpy as np
import pytest
import torch
from torch import nn

from veriscore.calibration.rounding import round_half_up_band
from veriscore.data.ingest import RUBRIC_COLUMNS, load_dataset
from veriscore.models.awp import AWP
from veriscore.models.losses import (
    HEADS,
    NUM_THRESHOLDS,
    MultiTaskOrdinalLoss,
    bands_to_cumulative,
    corn_loss,
    cumulative_bce,
    cumulative_probabilities,
    expected_band,
    monotonicity_penalty,
    rubric_coupling_loss,
)

NAN = float("nan")
LN2 = math.log(2)


def random_logits(batch: int = 4, **kwargs) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(batch, 5, 16, generator=generator, **kwargs).requires_grad_()


# --- Bands and probabilities -------------------------------------------------------------------


def test_bands_to_cumulative() -> None:
    targets, mask = bands_to_cumulative(torch.tensor([[1.0, 6.5], [9.0, NAN]]))
    assert targets.sum(dim=-1).tolist() == [[0, 11], [16, 0]]
    assert mask.tolist() == [[True, True], [True, False]]
    # Decoding perfect targets returns the band for all 17 values.
    bands = torch.arange(1.0, 9.5, 0.5)
    targets, _ = bands_to_cumulative(bands)
    assert (1 + 0.5 * targets.sum(dim=-1)).tolist() == bands.tolist()


@pytest.mark.parametrize("head", HEADS)
def test_expected_band_bounds(head) -> None:
    extreme = torch.tensor([-1e4, 1e4]).unsqueeze(-1).expand(2, NUM_THRESHOLDS)
    assert expected_band(extreme, head).tolist() == [1.0, 9.0]
    bands = expected_band(random_logits(50) * 5, head)
    assert bands.shape == (50, 5)
    assert ((bands >= 1) & (bands <= 9)).all()


def test_corn_probabilities_are_cumulative_products() -> None:
    logits = random_logits()
    p = cumulative_probabilities(logits, "corn")
    torch.testing.assert_close(p, logits.sigmoid().cumprod(dim=-1))
    assert (p[..., 1:] <= p[..., :-1]).all()
    with pytest.raises(ValueError, match="head"):
        cumulative_probabilities(logits, "softmax")


# --- Ordinal terms -----------------------------------------------------------------------------


def test_cumulative_bce_values() -> None:
    logits = torch.zeros(2, 2, 16)
    logits[1, 0] = 3.0
    loss = cumulative_bce(logits, torch.tensor([[5.0, NAN], [9.0, NAN]]))
    # Row 0 is ln 2 at every threshold; row 1 has target 1 everywhere, softplus(-3).
    assert loss.tolist() == pytest.approx([(LN2 + math.log1p(math.exp(-3))) / 2, 0.0])


def test_corn_loss_on_a_hand_computed_case() -> None:
    logits = torch.zeros(2, 1, 16)
    logits[:, 0, 0], logits[:, 0, 1], logits[:, 0, 2] = 2.0, -1.0, 50.0
    # Band 1.0 enters threshold 0 only (target 0). Band 1.5 enters threshold 0 (target 1) and
    # threshold 1 (target 0). Threshold 2 has no rows, so its logit must not matter.
    expected = (np.logaddexp(0, 2) + np.logaddexp(0, -2) + np.logaddexp(0, -1)) / 3
    assert corn_loss(logits, torch.tensor([[1.0], [1.5]])).item() == pytest.approx(expected)


def test_monotonicity_zero_when_ordered() -> None:
    ordered = torch.linspace(4, -4, 16).expand(2, 5, 16)
    assert monotonicity_penalty(ordered).item() == 0
    assert monotonicity_penalty(torch.zeros(2, 5, 16)).item() == 0

    inverted = torch.full((1, 1, 16), -50.0)
    inverted[..., 7] = 0.0  # p jumps from 0 to 0.5 once
    assert monotonicity_penalty(inverted).item() == pytest.approx(0.25 / 15)
    assert monotonicity_penalty(ordered.flip(-1)).item() > 0
    assert monotonicity_penalty(ordered.flip(-1), "corn").item() == 0


def test_coupling_uses_complete_rows_only() -> None:
    logits = torch.full((2, 5, 16), -1e4)
    logits[:, 1:, :2] = 1e4  # overall 1.0, sub-scores 2.0
    logits[1, 1:, :] = 1e4  # second row: sub-scores 9.0
    mask = torch.ones(2, 5, dtype=torch.bool)
    assert rubric_coupling_loss(logits, mask).item() == pytest.approx((0.5 + 7.5) / 2)
    mask[1, 3] = False
    assert rubric_coupling_loss(logits, mask).item() == pytest.approx(0.5)

    logits = random_logits()
    empty = rubric_coupling_loss(logits, torch.zeros(4, 5, dtype=torch.bool))
    empty.backward()
    assert empty.item() == 0 and logits.grad.abs().sum() == 0


# --- Total loss --------------------------------------------------------------------------------


def test_total_is_the_documented_sum() -> None:
    logits, bands = random_logits(), torch.tensor([[6.5, 7.5, 6.0, 6.0, 6.0]] * 4)
    parts = MultiTaskOrdinalLoss(0.3, 0.2, sub_score_weight=0.5, huber_weight=0.1)(logits, bands)
    weights = torch.tensor([1, 0.5, 0.5, 0.5, 0.5]) / 3
    assert parts["ordinal"].item() == pytest.approx(
        (weights * cumulative_bce(logits, bands)).sum().item()
    )
    total = (
        parts["ordinal"] + 0.1 * parts["huber"] + 0.3 * parts["monotonicity"]
        + 0.2 * parts["coupling"]
    )
    assert parts["total"].item() == pytest.approx(total.item())


@pytest.mark.parametrize("uncertainty", [False, True])
@pytest.mark.parametrize("head", HEADS)
def test_missing_subscores_masked(head, uncertainty) -> None:
    loss_fn = MultiTaskOrdinalLoss(uncertainty_weighting=uncertainty, head=head)
    bands = torch.tensor(
        [[6.0, 6.0, 6.0, 6.0, 6.0], [7.0, NAN, NAN, NAN, NAN], [5.0, 5.0, NAN, 5.0, 5.0],
         [NAN, NAN, NAN, NAN, NAN]]
    )
    logits = random_logits()
    loss_fn(logits, bands)["total"].backward()
    assert torch.isfinite(logits.grad).all()
    touched = logits.grad.abs().sum(dim=-1) > 0
    assert torch.equal(touched, ~torch.isnan(bands))

    # The value of an unobserved logit is irrelevant as well.
    changed = logits.detach().clone()
    changed[torch.isnan(bands)] = 7.0
    assert loss_fn(changed, bands)["total"].item() == loss_fn(logits, bands)["total"].item()


@pytest.mark.parametrize("uncertainty", [False, True])
@pytest.mark.parametrize("head", HEADS)
def test_fully_missing_batch_is_a_differentiable_zero(head, uncertainty) -> None:
    loss_fn = MultiTaskOrdinalLoss(uncertainty_weighting=uncertainty, head=head)
    logits = random_logits()
    total = loss_fn(logits, torch.full((4, 5), NAN))["total"]
    total.backward()
    assert total.item() == 0
    assert logits.grad.abs().sum() == 0


def test_baseline_weights_leave_sub_scores_untrained() -> None:
    loss_fn = MultiTaskOrdinalLoss(0.0, 0.0, sub_score_weight=0.0, huber_weight=0.0)
    logits, bands = random_logits(), torch.full((4, 5), 6.0)
    total = loss_fn(logits, bands)["total"]
    total.backward()
    assert logits.grad[:, 1:].abs().sum() == 0
    assert logits.grad[:, 0].abs().sum() > 0
    assert total.item() == pytest.approx(cumulative_bce(logits, bands)[0].item())


def test_uncertainty_weighting_ignores_unobserved_tasks() -> None:
    loss_fn = MultiTaskOrdinalLoss(0.0, 0.0, uncertainty_weighting=True, huber_weight=0.0)
    with torch.no_grad():
        loss_fn.log_variances.copy_(torch.tensor([0.4, 1.0, 1.0, 1.0, -2.0]))
    logits = random_logits()
    bands = torch.tensor([[6.0, 7.0, NAN, NAN, NAN]] * 4)
    total = loss_fn(logits, bands)["total"]
    overall, tr = cumulative_bce(logits, bands)[:2].tolist()
    expected = (math.exp(-0.4) * overall + 0.2 + math.exp(-1) * tr + 0.5) / 5
    assert total.item() == pytest.approx(expected)
    total.backward()
    assert loss_fn.log_variances.grad[:2].abs().min() > 0
    assert loss_fn.log_variances.grad[2:].tolist() == [0, 0, 0]
    assert MultiTaskOrdinalLoss().log_variances is None


@pytest.mark.parametrize("head", HEADS)
def test_gradients_match_finite_differences(head) -> None:
    loss_fn = MultiTaskOrdinalLoss(head=head)
    bands = torch.tensor([[6.0, 6.5, 5.0, 6.0, 7.0], [7.0, NAN, 6.0, NAN, 8.0]])
    logits = random_logits(2, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda x: loss_fn(x, bands)["total"], logits)


@pytest.mark.parametrize("head", HEADS)
def test_half_precision_logits_stay_finite(head) -> None:
    loss_fn = MultiTaskOrdinalLoss(head=head)
    logits = torch.full((2, 5, 16), 6e4, dtype=torch.float16)
    logits[1] = -6e4
    logits.requires_grad_()
    bands = torch.tensor([[1.0] * 5, [9.0, NAN, 9.0, 9.0, 9.0]])
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        total = loss_fn(logits, bands)["total"]
    total.backward()
    assert total.dtype == torch.float32
    assert torch.isfinite(total) and torch.isfinite(logits.grad).all()


def test_training_on_the_loss_recovers_the_bands() -> None:
    bands = torch.tensor([[6.5, 7.0, 6.0, 6.5, 6.5], [4.0, 4.0, NAN, 4.5, 4.0]])
    logits = torch.zeros(2, 5, 16, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.3)
    loss_fn = MultiTaskOrdinalLoss(coupling_weight=0.0)
    for _ in range(100):
        optimizer.zero_grad()
        loss_fn(logits, bands)["total"].backward()
        optimizer.step()
    seen = ~torch.isnan(bands)
    assert (expected_band(logits) - bands)[seen].abs().max() < 0.05


def test_sample_rows_follow_the_rounding_rule(sample_csv) -> None:
    frame = load_dataset(sample_csv).frame
    mean = frame[list(RUBRIC_COLUMNS)].mean(axis=1).to_numpy()
    np.testing.assert_array_equal(round_half_up_band(mean), frame["overall"])


# --- AWP ---------------------------------------------------------------------------------------


@pytest.fixture
def model() -> nn.Module:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 1))
    net(torch.randn(5, 6)).square().mean().backward()
    return net


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return copy.deepcopy(model.state_dict())


def same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(a[name], b[name]) for name in a)


def test_awp_restores_weights(model) -> None:
    clean = snapshot(model)
    awp = AWP(model, adv_lr=1.0, adv_eps=1e-2)
    awp.attack()
    for name, param in model.named_parameters():
        moved = (param - clean[name]).abs()
        if "weight" in name:
            assert moved.max() > 0
            assert (moved <= 1e-2 * clean[name].abs() * (1 + 1e-4)).all()
        else:
            assert moved.max() == 0
    awp.attack()  # a repeated attack keeps the first backup and its box
    for name, param in model.named_parameters():
        assert ((param - clean[name]).abs() <= 1e-2 * clean[name].abs() * (1 + 1e-4)).all()
    awp.restore()
    assert same(snapshot(model), clean)
    assert not awp._backup


def test_awp_step_follows_the_gradient_inside_the_box(model) -> None:
    clean, weight = snapshot(model), model[0].weight
    AWP(model, adv_lr=1e-4, adv_eps=1.0).attack()
    delta = 1e-4 * weight.grad / weight.grad.norm() * clean["0.weight"].norm()
    inside = delta.abs() < clean["0.weight"].abs()
    torch.testing.assert_close(
        weight.detach()[inside], (clean["0.weight"] + delta)[inside], rtol=1e-6, atol=1e-7
    )


def test_awp_raises_the_loss(model) -> None:
    x = torch.randn(5, 6)
    model.zero_grad()
    before = model(x).square().mean()
    before.backward()
    AWP(model, adv_lr=1e-3, adv_eps=1e-2).attack()
    assert model(x).square().mean() > before


def test_awp_skips_unusable_gradients(model) -> None:
    clean = snapshot(model)
    model[0].weight.grad[0, 0] = NAN
    model[2].weight.grad.zero_()
    awp = AWP(model)
    awp.restore()  # nothing to restore yet
    awp.attack()
    assert same(snapshot(model), clean)
    model.zero_grad(set_to_none=True)
    awp.attack()
    assert same(snapshot(model), clean)


def test_awp_keeps_gradients_for_accumulation(model) -> None:
    before = {name: p.grad.clone() for name, p in model.named_parameters()}
    awp = AWP(model, adv_lr=1e-2)
    awp.attack()
    awp.restore()
    assert all(torch.equal(p.grad, before[name]) for name, p in model.named_parameters())
