"""XOR components loaded by the isolated worker in failure and recovery tests."""

import atexit
import hashlib
import json
import os
import time
from copy import deepcopy
from itertools import islice

import numpy as np

from automl.dataset import Dataset
from automl.dataset.catalog import json_bytes
from automl.evaluator import Evaluator
from automl.experiment.runtime import Interrupted
from automl.model import Model
from automl.trainer import Trainer
from automl.transform import Transform, TransformResult
from examples.xor.components.learning import MiniBatch
from examples.xor.components.scoring import Accuracy, ErrorRate


def wait_for_stop(context):
    deadline = time.monotonic() + 60
    while not context.stop_requested():
        if time.monotonic() >= deadline:
            raise TimeoutError("test did not request a stop")
        time.sleep(0.03)


class ParallelMiniBatch(MiniBatch):
    fail_training = False

    def train(self, components, context, *, start_method):
        result = super().train(components, context, start_method=start_method)
        context.evaluate_async(components, checkpoint=result["checkpoint"], planned=True)
        if self.fail_training:
            raise ValueError("trainer failed after saving its XOR checkpoint")
        wait_for_stop(context)
        raise Interrupted("trainer stopped after its last round")


class FailingParallelMiniBatch(ParallelMiniBatch):
    fail_training = True


class RequireBest(MiniBatch):
    def train(self, components, context, *, start_method):
        result = super().train(components, context, start_method=start_method)
        if result["checkpoint"] is None:
            result.update(evaluation_disposition="failed", evaluation_reason="XOR test needs a validated checkpoint")
        return result


class MixedValidation(Evaluator):
    """One validation has perfect but incomplete predictions, the other has one error."""

    def __init__(self, metric, partial_round, split="validation"):
        self.metric = metric
        self.partial_round = partial_round
        self.split = split

    @classmethod
    def selection_metrics(cls, settings):
        return (settings["metric"],)

    def evaluate(self, components, context, model, *, predictions=None):
        current = context.history.get_evaluation(context.run_id, context.evaluation_id)
        labels = {"validation/0": 0, "validation/1": 1, "validation/2": 1}
        if current["target"]["progress"]["rounds"] != self.partial_round:
            labels["validation/3"] = 1
        scorer = Accuracy if self.metric == "accuracy" else ErrorRate
        return scorer(self.split, on_error="continue").evaluate(
            components, context, None, predictions=json.dumps(labels).encode())


class StopAfterTwoResults(ErrorRate):
    def evaluate(self, components, context, model, *, predictions=None):
        record = context.record_result

        def record_then_wait(result_id, target, value, **provenance):
            record(result_id, target, value, **provenance)
            if result_id == "test/1":
                wait_for_stop(context)

        context.record_result = record_then_wait
        return super().evaluate(components, context, model, predictions=predictions)


class BadWorkerExit(MiniBatch):
    def train(self, components, context, *, start_method):
        # Only the detached worker exits, after it has persisted both stage results.
        atexit.register(os._exit, 7)
        return super().train(components, context, start_method=start_method)


class InterimErrorRate(ErrorRate):
    def evaluate(self, components, context, model, *, predictions=None):
        record = context.record_result

        def publish_first(result_id, target, value, **provenance):
            record(result_id, target, value, **provenance)
            if result_id == "test/0":
                ref = {"kind": "result", "run_id": context.run_id, "evaluation_id": context.evaluation_id,
                       "result_id": result_id}
                context.publish_aggregate("first_error_rate", float(not value["correct"]),
                                          {"split": self.split}, True, [ref])

        context.record_result = publish_first
        return super().evaluate(components, context, model, predictions=predictions)


class UnbatchedXor(Trainer):
    def train(self, components, context, *, start_method):
        version, data = context.open_dataset(components)
        catalog = components.create("dataset", Dataset)
        transform = components.create("transform", Transform)
        prepared = []
        for sample in islice(data.iter_samples(split="train"), 2):
            scaled, stage = transform.apply_stage([sample.data], input={
                "dataset_version": version, "sample_id": sample.sample_id,
            })
            recipe = {
                "stages": [stage], "batched": True,
                "expected_sha256": hashlib.sha256(json_bytes(scaled)).hexdigest(),
            }
            generated = catalog.register_generated(sample.sample_id, content=scaled.tolist(), recipe=recipe)
            prepared.append((generated, scaled, sample.metadata["label"]))

        model = context.prepare_model(components)
        context.start_training(model.state_dict(), {}, {"step": 0})
        generated, scaled, label = prepared[0]
        catalog.ensure_recipe(generated)
        for position in (1, 2):
            model.update(scaled, [label], 0.1)
            use = dict(usage_id=f"use-{position}", position=position, sample_ids=[generated],
                       dataset_version=version, split="train", generated={0: "dataset"})
            context.add(**use)
            context.add(**use)  # Lost acknowledgement of the same use.
            if position == 1:
                context.save_checkpoint(model_state=model.state_dict(), training_state={},
                                        progress={"step": position}, usage_range=position)
        return {"usage_range": 2}


class DrawScale(Transform):
    stateful = True
    reproduction_schema = "drawn-scale-v1"

    def __init__(self, seed=17):
        self.rng = np.random.default_rng(seed)

    def export_state(self):
        return self.rng.bit_generator.state

    def import_state(self, state):
        self.rng.bit_generator.state = state

    def apply(self, data, *, reproduction=None):
        value = int(self.rng.integers(1, 10)) if reproduction is None else reproduction["scale"]
        return TransformResult(np.asarray(data) * value, {"scale": value})


class IncompleteContinuation(DrawScale):
    import_state = Transform.import_state


class DrawWindow(DrawScale):
    reproduction_schema = "window-v1"

    def apply(self, data, *, reproduction=None):
        inputs = np.asarray(data)
        start = int(self.rng.integers(inputs.shape[1])) if reproduction is None else reproduction["start"]
        return TransformResult(inputs[:, start:start + 1], {"start": start, "length": 1})


class AddOffset(Transform):
    def __init__(self, offset=1):
        self.offset = offset

    def apply(self, data, *, reproduction=None):
        if reproduction is not None and reproduction != {"offset": self.offset}:
            raise ValueError("Wrong offset")
        return TransformResult(np.asarray(data) + self.offset, {"offset": self.offset})


class RecordTrainingInputs(Model):
    def __init__(self):
        self.updates = []

    def update(self, values, labels):
        self.updates.append({"data": np.asarray(values).tolist(), "labels": labels.copy()})

    def state_dict(self):
        return {"updates": deepcopy(self.updates)}

    def load_state_dict(self, state):
        self.updates = deepcopy(state["updates"])


class TransformedOccurrences(Trainer):
    def train(self, components, context, *, start_method):
        version, data = context.open_dataset(components)
        catalog = components.create("dataset", Dataset)
        components_by_stage = {name: components.create(name, Transform) for name in ("offset", "scale", "crop")}
        offset, scale, crop = (components_by_stage[name] for name in ("offset", "scale", "crop"))
        prepared = []
        for sample in data.iter_samples(split="train"):
            shifted, shift_stage = offset.apply_stage([sample.data], input={
                "dataset_version": version, "sample_id": sample.sample_id,
            })
            value, scale_stage = scale.apply_stage(shifted, input={"stage": 0})
            recipe = {"stages": [shift_stage, scale_stage], "batched": True,
                      "expected_sha256": hashlib.sha256(json_bytes(value)).hexdigest()}
            attach_later = sample.sample_id == "train/2"
            identifier = catalog.register_generated(sample.sample_id, **(
                {"content": value} if attach_later else {"recipe": recipe}
            ))
            prepared.append((identifier, value, sample.metadata["label"], recipe if attach_later else None))
        model = context.prepare_model(components)
        context.start_training(model_state=model.state_dict(), training_state={}, progress={"step": 0})
        # Middle sample is prepared and registered, but never used for an update.
        for position, (identifier, base, label, late_recipe) in enumerate([prepared[0], prepared[0], prepared[2]], 1):
            window, crop_stage = crop.apply_stage(base, input={
                "dataset_version": version, "generated_sample_id": identifier,
            })
            shifted, shift_stage = offset.apply_stage(window, input={"stage": 0})
            values, scale_stage = scale.apply_stage(shifted, input={"stage": 1}, applied=position != 1)
            model.update(values, [label])
            submitted = dict(usage_id=str(position), position=position, sample_ids=[identifier],
                             dataset_version=version, split="train", generated={0: "dataset"},
                             details={"transform_stages": [crop_stage, shift_stage, scale_stage]})
            recorded = context.add(**submitted)
            if late_recipe is not None:
                catalog.ensure_recipe(identifier, recipe=late_recipe)
            assert context.add(**submitted) == recorded
            if position == 2:
                context.save_checkpoint(model_state=model.state_dict(), training_state={},
                                        progress={"step": 2}, usage_range=2)
        return {"usage_range": 3}


class SavedAccuracy(Evaluator):
    """Compute accuracy for selected XOR measurements from a previous evaluation."""

    uses_saved_measurements = True

    def __init__(self, run, evaluation, sample_ids):
        self.run = run
        self.evaluation = evaluation
        self.sample_ids = sample_ids

    @classmethod
    def evaluation_lineage(cls, settings):
        return {"relation": "reaggregation", "source_evaluations": [(settings["run"], settings["evaluation"])]}

    def evaluate(self, components, context, model, *, predictions=None):
        assert model is None and predictions is None
        correct = 0
        inputs = []
        for sample_id in self.sample_ids:
            row = context.history.get_result(self.run, self.evaluation, sample_id)
            correct += row["value"]["correct"]
            inputs.append({"kind": "result", "run_id": self.run, "evaluation_id": self.evaluation,
                           "result_id": sample_id})
        context.publish_aggregate("accuracy", correct / len(inputs), {"sample_ids": self.sample_ids}, False, inputs)
        return {"complete": True, "aggregate_ids": ["accuracy"]}
