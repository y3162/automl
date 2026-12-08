"""Apply recorded chunk intervals to aligned DNS waveform pairs."""

from collections.abc import Mapping
from copy import deepcopy

import numpy as np
import torch

from automl.experiment.values import json_text, parse_json
from automl.transform import Transform, TransformResult


class DNSChunkTransform(Transform):
    """Slice both mono waveforms at the same half-open sample interval."""

    reproduction_schema = "dns_chunk_v1"

    def __init__(self, settings):
        if settings:
            raise ValueError("DNSChunkTransform expects empty settings")
        self.settings = {}

    def apply(self, data, *, reproduction=None) -> TransformResult:
        if not isinstance(reproduction, Mapping) or reproduction.keys() != {"start", "stop"}:
            raise ValueError("DNS chunk requires start and stop sample positions")
        start, stop = reproduction["start"], reproduction["stop"]
        noisy, clean = data
        if noisy.ndim != 1 or noisy.shape != clean.shape:
            raise ValueError("DNS chunk requires aligned mono waveforms")
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(noisy):
            raise ValueError(f"DNS chunk [{start}, {stop}) is outside its waveform")
        return TransformResult(
            data=(noisy[start:stop], clean[start:stop]),
            reproduction={"start": start, "stop": stop},
        )


DEFAULT_TRANSFORM_CONFIG = {
    "implementation": f"{DNSChunkTransform.__module__}.{DNSChunkTransform.__qualname__}",
    "settings": {},
}


def configured_transform(components):
    """Return the selected stateless Transform and a JSON description for continuation."""
    if "transform" not in components:
        return DNSChunkTransform({}), None, deepcopy(DEFAULT_TRANSFORM_CONFIG)

    transform = components["transform"]
    if not callable(getattr(transform, "apply", None)) or getattr(transform, "stateful", False):
        raise ValueError("TF-Locoformer requires a stateless Transform with an apply method")
    settings = getattr(transform, "settings", None)
    if not isinstance(settings, Mapping):
        raise ValueError("TF-Locoformer requires the Transform to expose its settings")
    implementation = type(transform)
    config = {
        "implementation": f"{implementation.__module__}.{implementation.__qualname__}",
        "settings": parse_json(json_text(dict(settings))),
    }
    return transform, "transform", config


def transform_batch(data, refs, transform):
    """Load each pair, apply the chosen interval, and retain the returned conditions."""
    noisy_rows, clean_rows, reproductions = [], [], []
    for ref in refs:
        result = transform.apply(data.load_pair(ref.sample_id), reproduction={"start": ref.start, "stop": ref.stop})
        noisy, clean = result.data
        noisy_rows.append(noisy)
        clean_rows.append(clean)
        reproductions.append(deepcopy(result.reproduction))
    noisy = torch.from_numpy(np.stack(noisy_rows))
    clean = torch.from_numpy(np.stack(clean_rows))
    return noisy, clean, tuple(reproductions)
