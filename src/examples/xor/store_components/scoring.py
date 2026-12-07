"""Record XOR measurements from a checkpoint, predictions, or a prior measurement."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from automl import runtime
from automl.experiment.state import json_bytes

from ..components.features import feature_array
from ..components.scoring import Accuracy as _Accuracy
from ..components.scoring import ErrorRate as _ErrorRate
from ..components.scoring import _read_predictions
from .model import read_checkpoint


def _check_stop():
    if runtime.stop_requested():
        raise runtime.Interrupted("XOR evaluation interrupted")


class Accuracy(_Accuracy):
    def __init__(self, settings):
        settings = settings.copy()
        self.ordinal = settings.pop("ordinal", -1)
        self.save_predictions = settings.pop("save_predictions", False)
        if type(self.ordinal) is not int or type(self.save_predictions) is not bool:
            raise ValueError("XOR evaluation requires an integer ordinal and boolean save_predictions")
        super().__init__(**_Accuracy.resolve_settings(settings, Path.cwd()))

    def evaluate(self, components):
        _check_stop()
        target = runtime.evaluation_input()
        kind = target["input_kind"]
        predictions = selected = None
        if kind == "checkpoint":
            model = deepcopy(components["model"])
            _, state = read_checkpoint(target["input_checkpoint_id"])
            model.load_state_dict(state["models"]["model"])
            components = {**components, "model": model}
        elif kind == "prediction":
            version_id = target["input_version_id"]
            version = runtime.read("version", version_id=version_id).payload
            if len(version["samples"]) != 1:
                raise ValueError("XOR prediction input must contain one JSON file")
            sample = runtime.read("sample", version_id=version_id, sample_id=version["samples"][0]["sample_id"])
            predictions = _read_predictions(sample.blobs[sample.payload["digest"]])
        elif kind == "evaluation_blob":
            output = runtime.read(
                "evaluation_blob", evaluation_id=target["input_blob_evaluation_id"], name=target["input_blob_name"],
            )
            predictions = _read_predictions(output.blobs[output.payload["digest"]])
        elif kind == "measurement":
            version_id = target["input_measurement_version_id"]
            sample_id = target["input_measurement_sample_id"]
            measurement = runtime.read(
                "measurement", evaluation_id=target["input_measurement_evaluation_id"],
                version_id=version_id, sample_id=sample_id,
            ).payload
            predictions = {sample_id: measurement["value"]["prediction"]}
            selected = version_id, sample_id
        else:
            raise ValueError(f"unknown XOR evaluation input {kind!r}")

        evaluation_id = runtime.record_evaluation(self.ordinal)
        report = self.score(components, evaluation_id=evaluation_id, predictions=predictions, selected=selected)
        if not report["complete"]:
            raise ValueError(report["incomplete_reason"])

    def score(self, components, *, evaluation_id, validation=False, predictions=None, selected=None):
        """Measure a split, including validation during the training stage."""
        _check_stop()
        version_id, samples = components["dataset"].open_split(self.split)
        if selected is not None:
            selected_version, selected_sample = selected
            samples = [sample for sample in samples if sample.sample_id == selected_sample]
            if version_id != selected_version or not samples:
                raise ValueError("the input measurement does not belong to the configured XOR data split")

        if predictions is None:
            model = components["model"]
            transform = deepcopy(components.get("transform"))

            def predict(sample):
                rows = [sample.data]
                stages = []
                if transform is not None:
                    result = transform.apply(rows)
                    rows = result.data
                    stages.append({"component_name": "transform", "conditions": result.reproduction})
                features = feature_array(rows)
                if len(features) != 1:
                    raise ValueError("XOR transform changed the number of samples")
                return np.asarray(model.predict(features)).item(), stages
        else:
            def predict(sample):
                if sample.sample_id not in predictions:
                    raise ValueError(f"prediction file has no prediction for ID {sample.sample_id}")
                return predictions[sample.sample_id], []

        observed = {}

        def record_result(sample_id, value, stages):
            if stages:
                value = {**value, "transform_stages": stages}
            runtime.record_measurement(evaluation_id, version_id, sample_id, value)
            observed[sample_id] = value["prediction"]

        report = self.measure(
            samples, predict, by_id=predictions, record_result=record_result, check_stop=_check_stop,
            log_failure=lambda failure: None,
        )
        inputs = [{"version_id": version_id, "sample_id": sample_id} for sample_id in observed]
        value = {
            **report, "metric": self.metric, "split": self.split, "dataset_version": version_id,
            "on_error": self.on_error, "max_retries": self.max_retries,
        }
        if validation:
            value["validation"] = True
        _check_stop()
        if self.save_predictions:
            runtime.record_evaluation_blob(evaluation_id, "predictions.json", json_bytes(observed))
        # Commit the final scoring outcome after the measurements and optional output.
        runtime.record_aggregate(evaluation_id, 0, value, inputs)
        return report


class ErrorRate(Accuracy):
    metric = _ErrorRate.metric
    _score = _ErrorRate._score
