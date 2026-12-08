"""Alternate TF-Locoformer components for the frozen-source DDP test."""

import torch

from automl.transform import TransformResult
from methods.grad_match.tf_locoformer.v1.model import TFLocoformerModel
from methods.grad_match.tf_locoformer.v1.transform import DNSChunkTransform


class GainNetwork(torch.nn.Module):
    def __init__(self, network, initial_gain):
        super().__init__()
        self.network = network
        self.gain = torch.nn.Parameter(torch.tensor(initial_gain))
        self.register_buffer("input_power", torch.zeros(()))

    def forward(self, waveform):
        estimate = self.network(waveform) * self.gain * (1 + self.input_power)
        if self.training:
            self.input_power.copy_(waveform.detach().square().mean())
        return estimate


class GainModel(TFLocoformerModel):
    def __init__(self, settings):
        arguments = dict(settings)
        initial_gain = arguments.pop("initial_gain")
        super().__init__(arguments)
        self.network = GainNetwork(self.network, initial_gain)


class GainChunkTransform(DNSChunkTransform):
    def __init__(self, settings):
        super().__init__({})
        self.settings = dict(settings)

    def apply(self, data, *, reproduction=None):
        span = {key: reproduction[key] for key in ("start", "stop")}
        cropped = super().apply(data, reproduction=span)
        gain = reproduction.get("gain", self.settings["gain"])
        noisy, clean = cropped.data
        return TransformResult((noisy * gain, clean), {**cropped.reproduction, "gain": gain})
