"""Numerical checks for the speech method's waveform and feature boundaries."""

import torch


def require_finite(values, name):
    if not torch.isfinite(values).all():
        raise FloatingPointError(f"Non-finite values in {name}")


def require_mono(waveform, name):
    if (not isinstance(waveform, torch.Tensor) or waveform.ndim != 1
            or not waveform.numel() or not waveform.is_floating_point()):
        raise ValueError(f"Expected a nonempty floating-point mono waveform for {name}")
    require_finite(waveform, name)
