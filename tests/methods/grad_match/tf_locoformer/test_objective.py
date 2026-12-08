from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from methods.grad_match.tf_locoformer.v1.objective import (
    MultiResolutionL1Loss,
    WarmupReduceLROnPlateau,
    per_sample_si_snr,
)


@pytest.mark.parametrize(
    ("length", "expected_rows", "expected_gradients", "expected_snr"),
    [
        (
            173,
            [1681.445190, 1499.907471],
            [[10.910624, -24.105614, -21.673103, -3.428871],
             [-10.698484, 27.205498, -9.590222, 9.375070]],
            [7.947779, 8.186042],
        ),
        (
            1536,
            [5885.313477, 5960.522461],
            [[-4.509987, -5.065528, 1.378856, 2.981473],
             [0.825600, 12.223138, 5.862764, -0.303155]],
            [7.445962, 7.296305],
        ),
    ],
)
def test_dns_loss_gradient_and_si_snr(length, expected_rows, expected_gradients, expected_snr):
    # CPU loss/gradient goldens include short-waveform padding. SI-SNR uses ESPnet's DNS settings.
    generator = torch.Generator().manual_seed(145)
    target = torch.randn(2, length, generator=generator)
    estimate = 0.7 * target + 0.3 * torch.randn(2, length, generator=generator)
    estimate.requires_grad_()

    objective = MultiResolutionL1Loss()
    rows = objective.per_sample(estimate, target)
    loss = objective(estimate, target)
    gradient, = torch.autograd.grad(loss, estimate)
    snr = per_sample_si_snr(estimate, target)
    assert torch.isfinite(gradient).all()
    for actual, expected in (
        (rows, torch.tensor(expected_rows)),
        (loss, torch.tensor(expected_rows).mean()),
        (gradient[:, [0, 13, 50, -1]], torch.tensor(expected_gradients)),
        (snr, torch.tensor(expected_snr)),
    ):
        assert torch.isfinite(actual).all()
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=5e-5)


def test_dns_si_snr_clamp_zero_mean_and_sign():
    reference = torch.tensor([1., -1., 1., -1.], dtype=torch.float64)
    orthogonal = torch.tensor([1., 1., -1., -1.], dtype=torch.float64)
    estimate = torch.stack((2 * reference + 7, reference + orthogonal / 2,
                            orthogonal - 2, torch.zeros_like(reference)))
    score = per_sample_si_snr(estimate, reference.expand_as(estimate) + 5)
    expected = torch.tensor([70., 6.020599913, -70., -70.], dtype=torch.float64)
    torch.testing.assert_close(score, expected, rtol=0, atol=1e-6)


def _schedule(**settings):
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=0.001)
    return optimizer, WarmupReduceLROnPlateau(optimizer, **settings)


def test_dns_schedule_validation_during_warmup_and_plateau_after_warmup():
    optimizer, scheduler = _schedule()
    rate = optimizer.param_groups[0]
    assert rate["lr"] == 0.001
    for _ in range(3834):
        scheduler.step_batch()
    scheduler.step_validation(2.0)
    assert scheduler.last_epoch == 1
    assert scheduler.best == 2.0
    assert rate["lr"] == 0.001 * (4000 ** -1) * 3834

    for _ in range(3999 - 3834):
        scheduler.step_batch()
    assert rate["lr"] == 0.001 * (4000 ** -1) * 3999
    scheduler.step_batch()
    assert rate["lr"] == 0.001 * (4000 ** -1) * 4000
    scheduler.step_batch()
    assert scheduler.step_num == 4001
    assert rate["lr"] == 0.001

    scheduler.step_validation(1.0)
    for _ in range(3):
        scheduler.step_validation(1.0)
        assert rate["lr"] == 0.001
    scheduler.step_validation(1.0)
    scheduler.step_batch()
    assert rate["lr"] == 0.0005
    assert scheduler.last_epoch == 6
    assert scheduler.num_bad_epochs == 0


def test_scheduler_restore_preserves_pre_warmup_decay_and_cooldown():
    settings = {"warmup_steps": 4, "patience": 0, "cooldown": 1}
    optimizer, scheduler = _schedule(**settings)
    scheduler.step_batch()
    scheduler.step_validation(1.0)
    scheduler.step_validation(2.0)
    assert optimizer.param_groups[0]["lr"] == 0.000125
    assert scheduler.cooldown_counter == 1

    restored_optimizer, restored = _schedule(**settings)
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    restored.load_state_dict(deepcopy(scheduler.state_dict()))
    assert restored_optimizer.param_groups[0]["lr"] == 0.000125
    assert restored.cooldown_counter == 1

    for current in (scheduler, restored):
        for _ in range(4):
            current.step_batch()
        assert current.get_last_lr() == [0.001]
        current.step_validation(2.0)
        assert current.get_last_lr() == [0.001]
        current.step_validation(2.0)
        assert current.get_last_lr() == [0.0005]
    assert scheduler.state_dict() == restored.state_dict()
