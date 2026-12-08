"""Read TF-Locoformer checkpoints and check the recorded component conditions."""

from io import BytesIO

import torch

from automl import runtime
from automl.experiment.state import decode_states, json_bytes

from .transform import DEFAULT_TRANSFORM_CONFIG


VALIDATION_PROTOCOL = "espnet_recursive_average_reporter_v1"


def read_checkpoint(checkpoint_id):
    return decode_checkpoint(runtime.read("checkpoint", checkpoint_id=checkpoint_id))


def decode_checkpoint(response):
    content = response.blobs.get(response.payload["state_digest"])
    if content is None:
        raise ValueError(f"TF-Locoformer checkpoint {response.payload['checkpoint_id']} has no retained state")
    return decode_states(content)


def load_training(state):
    if not isinstance(state, bytes):
        raise ValueError("expected a TF-Locoformer training state")
    contents = torch.load(BytesIO(state), map_location="cpu", weights_only=True)
    if not isinstance(contents, dict) or contents.get("format") != "tf_locoformer_dns_v1":
        raise ValueError("unsupported TF-Locoformer training state format")
    if not isinstance(contents.get("dataset_version"), str) or not contents["dataset_version"]:
        raise ValueError("TF-Locoformer checkpoint requires a dataset version")
    return contents


def replay_component_settings(model, dataset, transform_config):
    implementation = type(model)
    return {
        "model": model.settings,
        "model_implementation": f"{implementation.__module__}.{implementation.__qualname__}",
        "dataset": getattr(dataset, "data_settings", {}),
        "transform": transform_config,
        "validation_protocol": VALIDATION_PROTOCOL,
    }


def validate_replay_components(recorded, current):
    if recorded.get("validation_protocol") != current["validation_protocol"]:
        raise ValueError("TF-Locoformer checkpoint uses a different validation protocol. "
                         "Use the original run's frozen source and settings for replay.")
    if recorded.get("model_implementation", current["model_implementation"]) != current["model_implementation"]:
        raise ValueError("TF-Locoformer checkpoint requires the recorded model implementation")
    for name in ("model", "dataset", "transform"):
        saved = recorded.get("transform", DEFAULT_TRANSFORM_CONFIG) if name == "transform" else recorded[name]
        if json_bytes(saved) != json_bytes(current[name]):
            raise ValueError(f"TF-Locoformer checkpoint requires matching {name} settings")
