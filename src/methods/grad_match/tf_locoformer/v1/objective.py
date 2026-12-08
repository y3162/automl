"""The DNS recipe's waveform objective, validation score, and LR schedule."""

import math
import warnings
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau


def _rectangular_stft(waveform: Tensor, window: int) -> Tensor:
    pad = window // 2
    if waveform.shape[-1] <= pad:
        waveform = F.pad(waveform, (0, pad + 1 - waveform.shape[-1]))
    # The CUDA STFT can round differently with an explicit all-ones window.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="A window was not provided", category=UserWarning)
        return torch.stft(
            waveform,
            n_fft=window,
            hop_length=pad,
            window=None,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )


class MultiResolutionL1Loss(nn.Module):
    """ESPnet mr_l1_tfd with the waveform and rectangular STFT terms."""

    def __init__(
        self,
        windows: Sequence[int] = (256, 512, 768, 1024),
        time_domain_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.windows = tuple(windows)
        if not self.windows or any(type(window) is not int or window < 2 or window % 2
                                   for window in self.windows):
            raise ValueError("windows must be a nonempty sequence of positive even integers")
        if (type(time_domain_weight) not in (int, float)
                or not 0 <= time_domain_weight <= 1):
            raise ValueError("time_domain_weight must be between 0 and 1")
        self.time_domain_weight = float(time_domain_weight)

    def per_sample(self, estimate: Tensor, target: Tensor) -> Tensor:
        """Sum the losses within each utterance, preserving the batch rows."""
        if estimate.shape != target.shape or estimate.ndim != 2 or estimate.numel() == 0:
            raise ValueError("estimate and target must have the same nonempty [batch, time] shape")
        predicted = estimate.float()
        reference = target.float()
        scale = torch.sum(predicted * reference, dim=-1, keepdim=True) / (
            torch.sum(predicted.square(), dim=-1, keepdim=True) + 1e-8
        )
        # Each branch computes its own product to match the float32 accumulation
        # in the reference backward pass.
        time_loss = (predicted * scale - reference).abs().sum(dim=-1)
        spectral_loss = torch.zeros_like(time_loss)
        for window in self.windows:
            ref_mag = _rectangular_stft(reference, window).abs()
            est_mag = _rectangular_stft(predicted * scale, window).abs()
            spectral_loss = spectral_loss + (est_mag - ref_mag).abs().sum(dim=(-2, -1))
        weight = self.time_domain_weight
        return time_loss * weight + (1.0 - weight) * spectral_loss / len(self.windows)

    def forward(self, estimate: Tensor, target: Tensor) -> Tensor:
        return self.per_sample(estimate, target).mean()


def per_sample_si_snr(estimate: Tensor, reference: Tensor, eps: float = 1e-7) -> Tensor:
    """Negate ESPnet's DNS SISNRLoss to report SI-SNR in dB for each utterance."""
    import fast_bss_eval

    clamp_db = -10 * math.log10(eps / (1 - eps))
    return -fast_bss_eval.si_sdr_loss(
        est=estimate, ref=reference, zero_mean=True, clamp_db=clamp_db, pairwise=False,
    )


class WarmupReduceLROnPlateau(ReduceLROnPlateau):
    """Apply ESPnet's batch warmup and independent validation plateau steps."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        warmup_steps: int = 4000,
        mode: Literal["min", "max"] = "min",
        factor: float = 0.5,
        patience: int = 3,
        threshold: float = 1e-4,
        threshold_mode: Literal["rel", "abs"] = "rel",
        cooldown: int = 0,
        min_lr: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        if type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        super().__init__(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            threshold=threshold,
            threshold_mode=threshold_mode,
            cooldown=cooldown,
            min_lr=min_lr,
            eps=eps,
        )
        self.warmup_steps = warmup_steps
        self.step_num = 0
        self.base_lrs = [float(group.setdefault("initial_lr", group["lr"]))
                         for group in optimizer.param_groups]

    def step_batch(self) -> None:
        """Advance after an optimizer update. The first update uses the base LR."""
        self.step_num += 1
        if self.step_num <= self.warmup_steps:
            scale = self.warmup_steps ** -1
            for group, base in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
                group["lr"] = base * scale * self.step_num
            self._last_lr = [group["lr"] for group in self.optimizer.param_groups]

    def step_validation(self, loss: float) -> None:
        """Track plateau state at each epoch boundary, including during warmup."""
        self.step(loss)
