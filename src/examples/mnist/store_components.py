"""IDX data and opaque checkpoint state shared by the Store-based MNIST examples."""

from contextlib import contextmanager
from hashlib import sha256

import numpy as np

from automl import runtime
from automl.experiment.state import decode_states, encode_states, json_bytes

from .data import MnistVersion, _check_identities
from .prepare import corpus_files


def _recipe(validation_size):
    return {
        "rule": "mnist-idx-v1",
        "validation_size": validation_size,
        "validation_slice": "tail of official training partition",
        "sample_shape": [1, 28, 28],
        "pixel_dtype": "float32",
        "pixel_divisor": 255,
    }


def _version_id(recipe, criteria):
    return sha256(json_bytes({"recipe": recipe, "criteria": criteria})).hexdigest()


class StoreMnistDataset:
    def __init__(self, settings):
        if settings.keys() - {"validation_size"}:
            raise ValueError("MNIST data settings accept validation_size")
        self.validation_size = settings.get("validation_size", 5000)
        if type(self.validation_size) is not int or self.validation_size <= 0:
            raise ValueError("MNIST validation_size must be a positive integer")

    @contextmanager
    def open(self, version_id=None):
        files = None
        size = self.validation_size
        if version_id is not None:
            version = runtime.read(record="version", version_id=version_id).payload
            recipe, criteria = version.get("recipe"), version.get("criteria")
            if not isinstance(recipe, dict) or not isinstance(criteria, dict):
                raise ValueError(f"Expected an IDX recipe for MNIST version {version_id}")
            size = recipe.get("validation_size")
            if recipe != _recipe(size) or _version_id(recipe, criteria) != version_id:
                raise ValueError(f"Unrecognized MNIST IDX recipe for version {version_id}")
            files = criteria.get("idx_files")
            _check_identities(files)
        opened = MnistVersion(corpus_files(runtime.external_corpus("mnist")), files, size)
        try:
            if version_id is None:
                version_id = self._register(opened, size)
            yield version_id, opened
        finally:
            opened.close()

    @staticmethod
    def _register(dataset, validation_size):
        recipe = _recipe(validation_size)
        criteria = {"idx_files": dataset.files, "comparison": "sha256"}
        version_id = _version_id(recipe, criteria)
        samples = []
        for split, (partition, begin, end) in dataset.partitions.items():
            for index in range(begin, end):
                sample_id = f"{partition}/{index}"
                samples.append({
                    "sample_id": sample_id,
                    "split": split,
                    "sample_inputs": [{"input_ordinal": 0, "external_sample_id": sample_id}],
                })
        runtime.register_version("dataset", {
            "version_id": version_id,
            "kind": "recipe",
            "recipe": recipe,
            "criteria": criteria,
            "version_inputs": [{
                "ordinal": 0,
                "kind": "corpus",
                "corpus_id": "mnist",
                "corpus_digest": sha256(json_bytes(dataset.files)).hexdigest(),
            }],
            "samples": samples,
        })
        return version_id


def save_checkpoint(ordinal, progress, models, training, position):
    states = {}
    for name, model in models.items():
        for parameter, value in model.parameters.items():
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite value in {name}.{parameter}")
        states[name] = model.state_dict()
    extents = [{"process": 0, "end_position": position}] if position else []
    return runtime.record_checkpoint(ordinal, progress, encode_states(states, training, progress), extents)


def read_checkpoint(checkpoint_id):
    result = runtime.read(record="checkpoint", checkpoint_id=checkpoint_id)
    digest = result.payload["state_digest"]
    if digest is None:
        raise ValueError(f"MNIST checkpoint {checkpoint_id} has no retained state")
    return decode_states(result.blobs[digest])


def restore_models(models, state, names=None):
    """Apply full named model states, leaving the other models freshly initialized."""
    selected = models if names is None else names
    for name in selected:
        if name not in models or name not in state["models"]:
            raise ValueError(f"MNIST checkpoint cannot initialize component {name!r}")
        models[name].load_state_dict(state["models"][name])


def starting_state(models):
    link = runtime.link()
    if link is None:
        return None
    if link["link_kind"] == "initialization":
        inputs = link["initialization_inputs"]
        names = {item["component_name"] for item in inputs}
        if len(names) != len(inputs) or not names <= models.keys():
            raise ValueError("MNIST initialization takes one checkpoint for each selected model")
        checkpoints = {item["checkpoint_id"] for item in inputs}
        states = {checkpoint: read_checkpoint(checkpoint) for checkpoint in checkpoints}
        for item in inputs:
            restore_models(models, states[item["checkpoint_id"]], [item["component_name"]])
        return None
    state = read_checkpoint(link["link_checkpoint_id"])
    restore_models(models, state)
    return state


def final_evaluators(settings):
    evaluators = settings.get("final_evaluators")
    if evaluators is not None and (
        not isinstance(evaluators, list) or any(not isinstance(name, str) or not name for name in evaluators)
    ):
        raise ValueError("final_evaluators must be an array of nonempty names or null")
    return evaluators
