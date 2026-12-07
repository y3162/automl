"""Train and score digit classifiers through the Store runtime."""

import json
import math
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import numpy as np

from automl import runtime
from automl.experiment.state import json_bytes

from ..store_components import (
    checkpoint_dataset_version, final_evaluators, read_checkpoint, restore_models, save_checkpoint, starting_state,
)
from .evaluation import Accuracy, _prediction_map
from .model import FlattenImages, MLPClassifier, SoftmaxClassifier
from .trainer import MiniBatchSGD


def _transform_state_mode(settings):
    mode = settings.pop("transform_state", "checkpoint")
    if mode not in ("checkpoint", "fresh"):
        raise ValueError("transform_state must be checkpoint or fresh")
    return mode


@contextmanager
def _transform_scope(transform, state=None):
    """Restore the caller's transform state after this procedure."""
    original = MiniBatchSGD.checkpoint_transform_states({}, transform=transform)
    try:
        if state is not None:
            MiniBatchSGD.restore_transform_states(state, transform=transform)
        yield original
    finally:
        MiniBatchSGD.restore_transform_states(original, transform=transform)


class StoreFlattenImages(FlattenImages):
    def __init__(self, settings):
        if settings:
            raise ValueError("FlattenImages does not accept settings")


class StoreSoftmaxClassifier(SoftmaxClassifier):
    def __init__(self, settings):
        super().__init__(**SoftmaxClassifier.resolve_settings(settings, Path.cwd()))


class StoreMLPClassifier(MLPClassifier):
    def __init__(self, settings):
        super().__init__(**MLPClassifier.resolve_settings(settings, Path.cwd()))


class StoreMiniBatchSGD(MiniBatchSGD):
    def __init__(self, settings):
        self.final_evaluators = final_evaluators(settings)
        values = {name: value for name, value in settings.items() if name != "final_evaluators"}
        self.transform_state = _transform_state_mode(values)
        super().__init__(**MiniBatchSGD.resolve_settings(values, Path.cwd()))

    def _update_epoch(self, model, transform, samples, version_id, epoch, position):
        order = np.random.default_rng([self.seed, epoch]).permutation(len(samples))
        total_loss = 0.0
        for batch_number, offset in enumerate(range(0, len(samples), self.batch_size), 1):
            batch = [samples[index] for index in order[offset:offset + self.batch_size]]
            features = transform.apply([sample.data for sample in batch])
            loss = model.update(features.data, [sample.metadata["label"] for sample in batch], self.learning_rate)
            for sample in batch:
                position += 1
                runtime.record_usage(0, position, version_id, sample.sample_id, {
                    "epoch": epoch, "batch": batch_number,
                    "transform": {"component": "transform", "reproduction": features.reproduction},
                })
            if not math.isfinite(loss):
                raise ValueError(f"non-finite MNIST training loss at epoch {epoch}")
            total_loss += loss * len(batch)
        runtime.record_log(f"training/epoch/{epoch}", json_bytes({
            "epoch": epoch, "loss": total_loss / len(samples), "learning_rate": self.learning_rate,
        }))
        return position

    def run(self, components):
        model, transform = components["model"], components["transform"]
        models = {"model": model}
        previous = starting_state(models)
        epoch, position, pending = 0, 0, False
        version_id = None
        if previous is not None:
            self.validate_resume(previous["training"], previous["progress"])
            epoch = previous["progress"]["epoch"]
            pending = previous["training"]["pending_validation"]
            version_id = checkpoint_dataset_version(previous["training"])

        with _transform_scope(transform) as fresh_state, components["dataset"].open(version_id) as (version_id, dataset):
            if previous is not None and self.transform_state == "checkpoint":
                self.restore_transform_states(previous["training"], transform=transform)
            samples = list(islice(dataset.iter_samples(split="train"), self.limit))
            if not samples:
                raise ValueError("empty MNIST training split")

            def save(pending_validation):
                progress = {"epoch": epoch}
                training = self.checkpoint_transform_states({
                    "pending_validation": pending_validation, "dataset_version": version_id,
                }, transform=transform)
                # Validate the same state representation a reader will decode.
                training = json.loads(json_bytes(training))
                self.restore_transform_states(training, transform=transform)
                self.validate_resume(training, progress)
                return save_checkpoint(epoch, progress, models, training, position), training

            if epoch == 0:
                save(False)
            best = None
            while pending or epoch < self.epochs:
                if runtime.stop_requested():
                    raise runtime.Interrupted("MNIST classifier stopped at an epoch boundary")
                if not pending:
                    epoch += 1
                    position = self._update_epoch(model, transform, samples, version_id, epoch, position)
                # Each validation measures a checkpoint that already contains the exact trained state.
                checkpoint, training = save(True)
                evaluation = runtime.record_evaluation(epoch, checkpoint_id=checkpoint)
                score = runtime.call_evaluator(
                    "validation", components["validation"].measure_checkpoint,
                    evaluation, version_id, dataset, model, transform, training, fresh_state=fresh_state,
                )
                if best is None or score > best[0]:
                    best = (score, checkpoint)
                pending = False

        if self.final_evaluators is None:
            return None
        if best is None:
            raise ValueError("MNIST classifier needs a validated checkpoint for final evaluation")
        return {"checkpoint_id": best[1], "evaluators": self.final_evaluators}


def _prediction_content(version_id):
    version = runtime.read(record="version", version_id=version_id).payload
    if version["kind"] != "bytes" or len(version["samples"]) != 1:
        raise ValueError("MNIST predictions require one sample containing a JSON object")
    sample = runtime.read(record="sample", version_id=version_id, sample_id=version["samples"][0]["sample_id"])
    return sample.blobs[sample.payload["digest"]]


class StoreAccuracy(Accuracy):
    def __init__(self, settings):
        self.ordinal = settings.get("ordinal", 0)
        if type(self.ordinal) is not int:
            raise ValueError("ordinal must be an integer")
        values = {name: value for name, value in settings.items() if name != "ordinal"}
        self.transform_state = _transform_state_mode(values)
        super().__init__(**Accuracy.resolve_settings(values, Path.cwd()))

    def measure_checkpoint(self, evaluation_id, version_id, dataset, model, transform, training, *, fresh_state=None):
        state = training if self.transform_state == "checkpoint" else fresh_state
        with _transform_scope(transform, state):
            return self.measure(evaluation_id, version_id, dataset, model, transform)

    def evaluate(self, components):
        incoming = runtime.evaluation_input()
        evaluation = runtime.record_evaluation(self.ordinal)
        if incoming["input_kind"] == "checkpoint":
            model, transform = components["model"], components["transform"]
            state = read_checkpoint(incoming["input_checkpoint_id"])
            restore_models({"model": model}, state)
            training = state["training"]
            with components["dataset"].open(checkpoint_dataset_version(training)) as (version_id, dataset):
                self.measure_checkpoint(evaluation, version_id, dataset, model, transform, training)
            return
        if incoming["input_kind"] == "prediction":
            content = _prediction_content(incoming["input_version_id"])
        elif incoming["input_kind"] == "evaluation_blob":
            output = runtime.read(
                "evaluation_blob", evaluation_id=incoming["input_blob_evaluation_id"],
                name=incoming["input_blob_name"],
            )
            content = output.blobs[output.payload["digest"]]
        else:
            raise ValueError("MNIST accuracy requires a checkpoint or predictions")
        predictions = json.loads(content, object_pairs_hook=_prediction_map)
        if not isinstance(predictions, dict):
            raise ValueError("MNIST predictions must map sample IDs to digits")
        with components["dataset"].open() as (version_id, dataset):
            self.measure(evaluation, version_id, dataset, None, None, predictions=predictions)

    def measure(self, evaluation_id, version_id, dataset, model, transform, *, predictions=None):
        observed, inputs = {}, []
        correct = 0
        for sample in islice(dataset.iter_samples(split=self.split), self.limit):
            if runtime.stop_requested():
                raise runtime.Interrupted("MNIST classification evaluation stopped")
            sample_id = sample.sample_id
            conditions = {}
            if predictions is None:
                features = transform.apply([sample.data])
                prediction = np.asarray(model.predict(features.data)).item()
                conditions["transform"] = {
                    "component": "transform", "position": len(observed) + 1, "reproduction": features.reproduction,
                }
            elif sample_id in predictions:
                prediction = predictions[sample_id]
            else:
                raise ValueError(f"no prediction for MNIST sample {sample_id!r}")
            if type(prediction) is not int or not 0 <= prediction < 10:
                raise ValueError(f"invalid digit prediction for MNIST sample {sample_id!r}")
            label = sample.metadata["label"]
            matched = prediction == label
            runtime.record_measurement(evaluation_id, version_id, sample_id, {
                "label": label, "prediction": prediction, "correct": matched, **conditions,
            })
            observed[sample_id] = prediction
            inputs.append({"version_id": version_id, "sample_id": sample_id})
            correct += matched
        if not observed:
            raise ValueError(f"empty MNIST evaluation split {self.split!r}")

        accuracy = correct / len(observed)
        runtime.record_aggregate(evaluation_id, 0, {
            "metric": "accuracy", "value": accuracy, "correct": correct, "count": len(observed),
            "split": self.split, "limit": self.limit,
        }, inputs)
        if self.save_predictions and predictions is None:
            runtime.record_evaluation_blob(evaluation_id, "predictions.json", json_bytes(observed))
        return accuracy
