"""XOR components loaded by the isolated worker in failure and recovery tests."""

import atexit
import json
import os
import time
from itertools import islice

from automl.dataset import Dataset
from automl.evaluator import Evaluator
from automl.experiment.runtime import Interrupted
from automl.trainer import Trainer
from automl.transform import Transform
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

        def record_then_wait(result_id, target, value):
            record(result_id, target, value)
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

        def publish_first(result_id, target, value):
            record(result_id, target, value)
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
            scaled = transform.apply([sample.data])
            recipe = {
                "input": [version, sample.sample_id], "transform": components.specs["transform"]["implementation"],
                "transform_version": "1", "conditions": scaled.reproduction,
            }
            generated = catalog.register_generated(sample.sample_id, content=scaled.data.tolist(), recipe=recipe)
            prepared.append((generated, scaled, sample.metadata["label"]))

        model = context.prepare_model(components)
        context.start_training(model.state_dict(), {}, {"step": 0})
        generated, scaled, label = prepared[0]
        catalog.ensure_recipe(generated)
        for position in (1, 2):
            model.update(scaled.data, [label], 0.1)
            use = dict(usage_id=f"use-{position}", position=position, sample_ids=[generated],
                       dataset_version=version, split="train", details={"reproduction": scaled.reproduction})
            context.add(**use)
            context.add(**use)  # Lost acknowledgement of the same use.
            if position == 1:
                context.save_checkpoint(model_state=model.state_dict(), training_state={},
                                        progress={"step": position}, usage_range=position)
        return {"usage_range": 2}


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
