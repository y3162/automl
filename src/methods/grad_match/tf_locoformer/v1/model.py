"""Waveform TF-Locoformer for 16 kHz DNS speech enhancement."""

from __future__ import annotations

import io
from copy import deepcopy
from typing import Any

import torch
from torch import nn

from .separator import TFLocoformerSeparator


class TFLocoformer(nn.Module):
    """Centered Hann STFT, direct complex spectrum prediction, and iSTFT."""

    def __init__(
        self,
        *,
        n_fft: int = 256,
        hop_length: int = 128,
        normalize_variance: bool = True,
        num_spk: int = 1,
        checkpoint_blocks: bool = False,
        **separator_settings: Any,
    ) -> None:
        super().__init__()
        if type(n_fft) is not int or n_fft < 2:
            raise ValueError("n_fft must be an integer >= 2")
        if type(hop_length) is not int or not 1 <= hop_length < n_fft:
            raise ValueError("hop_length must be a positive integer smaller than n_fft")
        if not isinstance(normalize_variance, bool):
            raise ValueError("normalize_variance must be a boolean")
        if type(num_spk) is not int or num_spk != 1:
            raise ValueError("DNS speech enhancement requires num_spk=1")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.normalize_variance = normalize_variance
        self.separator = TFLocoformerSeparator(checkpoint_blocks=checkpoint_blocks, **separator_settings)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Enhance a batch of mono waveforms with shape ``(batch, samples)``."""
        if waveform.ndim != 2 or waveform.shape[0] == 0:
            raise ValueError("waveform must have shape (batch, samples) with a nonempty batch")
        samples = waveform.shape[-1]
        if samples <= self.n_fft // 2:
            raise ValueError("input is too short for the configured STFT")

        with torch.autocast(waveform.device.type, enabled=False):
            if waveform.dtype in (torch.float16, torch.bfloat16):
                waveform = waveform.float()
            if self.normalize_variance:
                # ESPnet divides by the measured deviation and handles nonfinite results downstream.
                scale = waveform.std(dim=-1, keepdim=True)
            else:
                scale = waveform.new_ones((waveform.shape[0], 1))
            normalized = waveform / scale

            window = torch.hann_window(
                self.n_fft, periodic=True, dtype=normalized.dtype, device=normalized.device,
            )
            spectrum = torch.stft(
                normalized, self.n_fft, self.hop_length, window=window, center=True,
                pad_mode="reflect", return_complex=True,
            ).transpose(1, 2)
            prediction = self.separator(spectrum)[:, 0].transpose(1, 2)
            window = torch.hann_window(
                self.n_fft, periodic=True, dtype=prediction.real.dtype, device=prediction.device,
            )
            enhanced = torch.istft(
                prediction, self.n_fft, self.hop_length, window=window, center=True, length=samples,
            )
            return enhanced * scale


class TFLocoformerModel:
    """Construct the Store model component and serialize its network weights."""

    def __init__(self, settings: dict[str, Any]) -> None:
        unknown = settings.keys() - {"seed", "architecture", "checkpoint_blocks"}
        if unknown:
            raise ValueError(f"unknown TF-Locoformer model settings: {sorted(unknown)}")
        seed = settings.get("seed", 0)
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")
        architecture = deepcopy(settings.get("architecture", {}))
        if not isinstance(architecture, dict):
            raise ValueError("architecture must be an object")
        checkpoint_blocks = settings.get("checkpoint_blocks", False)
        self.settings = {"seed": seed, "architecture": architecture, "checkpoint_blocks": checkpoint_blocks}

        # Match the DNS recipe's ESPnet initialization without reseeding CUDA.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.network = TFLocoformer(checkpoint_blocks=checkpoint_blocks, **architecture)
            for name, parameter in self.network.named_parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
                elif ".bias" in name and parameter.ndim == 1:
                    nn.init.zeros_(parameter)
            for module in self.network.modules():
                if isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
                    module.reset_parameters()

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.network(waveform)

    def state_dict(self) -> bytes:
        output = io.BytesIO()
        torch.save({name: tensor.detach().cpu() for name, tensor in self.network.state_dict().items()}, output)
        return output.getvalue()

    def load_state_dict(self, state: bytes) -> None:
        self.network.load_state_dict(torch.load(io.BytesIO(state), map_location="cpu", weights_only=True))
