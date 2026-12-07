"""AutoML model construction and named module checkpoints for ASR-guided SE v1."""

import math
from dataclasses import asdict
from io import BytesIO

import torch

from automl import runtime
from automl.model import Model

from . import semambapp
from .config import GuidanceV1


_BACKBONES = {"semambapp": semambapp}
_SETTINGS = {"backbone", "architecture", "guidance", "seed"}


def _backbone(name):
    if not isinstance(name, str) or name not in _BACKBONES:
        raise ValueError(f"Unknown speech backbone {name!r}. Available: {', '.join(_BACKBONES)}")
    return _BACKBONES[name]


def save_tensors(state):
    buffer = BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def load_tensors(state):
    return torch.load(BytesIO(state), map_location="cpu", weights_only=True)


def read_checkpoint(checkpoint_id):
    result = runtime.read("checkpoint", checkpoint_id=checkpoint_id)
    digest = result.payload["state_digest"]
    if digest is None or result.blobs.get(digest) is None:
        raise ValueError(f"Speech checkpoint {checkpoint_id} has no retained state")
    return result.payload["progress"], load_tensors(result.blobs[digest])


def require_finite_state(value, name):
    """Reject a non-finite value in a speech checkpoint's nested state."""
    checks = {}

    def collect(value, path):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() or value.is_complex():
                checks.setdefault(value.device, []).append((path, torch.isfinite(value).all()))
        elif isinstance(value, dict):
            for key, child in value.items():
                collect(child, f"{path}.{key}")
        elif isinstance(value, (tuple, list)):
            for index, child in enumerate(value):
                collect(child, f"{path}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Non-finite checkpoint value {path}")

    collect(value, name)
    for tensors in checks.values():
        # Check the flags together to avoid synchronizing CUDA for every tensor.
        if not torch.stack([flag for _, flag in tensors]).all().item():
            path = next(path for path, flag in tensors if not flag.item())
            raise ValueError(f"Non-finite checkpoint tensor {path}")


class SpeechEnhancementModel(Model):
    """Own enhancement inference and the selected backbone's named checkpoint modules."""

    def __init__(self, architecture=None, guidance=None, seed=42, *, backbone="semambapp", asr=None):
        if isinstance(architecture, dict) and architecture.keys() & _SETTINGS:
            settings = architecture
        else:
            settings = {"architecture": architecture or {}, "guidance": guidance or {},
                        "seed": seed, "backbone": backbone}
        self._model_settings = settings = self.resolve_settings(settings, None)
        backbone, seed = settings["backbone"], settings["seed"]
        implementation = _backbone(backbone)
        self.guidance = GuidanceV1(**settings["guidance"])
        config = implementation.Architecture(**settings["architecture"])
        modules = implementation.build_modules(config, self.guidance, seed, asr=asr)
        self._module_names = tuple(modules)
        for name, module in modules.items():
            setattr(self, name, module)

    @classmethod
    def resolve_settings(cls, settings, root):
        unknown = set(settings) - _SETTINGS
        if unknown:
            raise ValueError(f"Unknown speech model settings {sorted(unknown)}")
        backbone = settings.get("backbone", "semambapp")
        config = _backbone(backbone).Architecture(**settings.get("architecture", {}))
        guidance = GuidanceV1(**settings.get("guidance", {}))
        seed = settings.get("seed", 42)
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative 63-bit integer")
        return dict(backbone=backbone, architecture=asdict(config), guidance=asdict(guidance), seed=seed)

    @classmethod
    def dependencies(cls, name, components, plan):
        settings = components[name]["settings"]
        packages = ["torch", "torchaudio", "nnAudio", "scipy", "librosa"]
        devices = [components[k]["settings"].get("device", "cpu") for k in ("trainer", "evaluator", "validation")
                   if k in components and (k != "trainer" or "train" in plan)]
        if settings["architecture"]["scan_backend"] == "fused" and any(
                torch.device(d).type == "cuda" for group in devices for d in (group if isinstance(group, list) else [group])):
            packages.extend(("mamba-ssm", "causal-conv1d", "triton"))
        if GuidanceV1(**settings["guidance"]).uses_asr:
            packages.extend(("nemo_toolkit", "numba"))
        return packages

    def replica(self):
        return type(self)(self._model_settings)

    def to(self, device):
        for name in self._module_names:
            getattr(self, name).to(device)
        return self

    def enhance(self, waveform, sample_rate=16000):
        """Enhance one noisy mono waveform at its original sample rate and length."""
        training = self.generator.training
        self.generator.eval()
        try:
            return self.generator.enhance(waveform, sample_rate)
        finally:
            self.generator.train(training)

    def recognizer(self, *, device=None):
        """Return the configured recognizer on the enhancement generator's device."""
        if device is not None:
            self.generator.to(device)
        return self.generator.recognizer()

    def state_dict(self):
        states = {name: getattr(self, name).state_dict() for name in self._module_names}
        require_finite_state(states, "model")
        return save_tensors(states)

    def load_state_dict(self, state):
        states = load_tensors(state) if isinstance(state, bytes) else state
        if set(states) != set(self._module_names):
            raise ValueError(f"Expected checkpoint states for {', '.join(self._module_names)}")
        for name in self._module_names:
            module = getattr(self, name)
            module.load_state_dict(states[name], strict=True)
            require_finite_state(module.state_dict(), name)
