"""Store constructors and checkpoint reading for the two XOR models."""

from pathlib import Path

from automl import runtime
from automl.experiment.state import decode_states

from ..components.model import ProductLogistic as _ProductLogistic
from ..components.model import TinyMLP as _TinyMLP


class TinyMLP(_TinyMLP):
    def __init__(self, settings):
        super().__init__(**_TinyMLP.resolve_settings(settings, Path.cwd()))


class ProductLogistic(_ProductLogistic):
    def __init__(self, settings):
        super().__init__(**_ProductLogistic.resolve_settings(settings, Path.cwd()))


def read_checkpoint(checkpoint_id):
    result = runtime.read("checkpoint", checkpoint_id=checkpoint_id)
    content = result.blobs.get(result.payload["state_digest"])
    if content is None:
        raise ValueError(f"XOR checkpoint {checkpoint_id} has no state")
    return result.payload, decode_states(content)
