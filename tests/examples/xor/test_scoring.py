import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from automl.dataset import Sample
from automl.evaluator import evaluate
from automl.experiment import Experiment
from automl.experiment.runtime import Interrupted
from examples.xor.components.model import ProductLogistic
from examples.xor.components.scoring import Accuracy, ErrorRate


class Context:
    run_id = "run"
    evaluation_id = "eval"

    def __init__(self, samples):
        self.samples = samples
        self.results = {}
        self.aggregates = {}
        self.logs = []

    def open_dataset(self, components):
        return "fixed", SimpleNamespace(iter_samples=lambda *, split: iter(self.samples))

    def stop_requested(self):
        return False

    def log(self, kind, **detail):
        self.logs.append((kind, detail))

    def record_result(self, result_id, target, value):
        assert result_id not in self.results
        self.results[result_id] = (target, value)

    def publish_aggregate(self, aggregate_id, value, conditions, provisional, inputs):
        for reference in inputs:
            assert reference == {
                "run_id": "run", "evaluation_id": "eval", "kind": "result",
                "result_id": reference["result_id"],
            }
            assert reference["result_id"] in self.results
        self.aggregates[aggregate_id] = (value, provisional, [i["result_id"] for i in inputs])


def sample(i):
    return Sample(str(i), [1, -1], {"label": i % 2})


@pytest.mark.parametrize(("model", "predictions", "reason"), [
    (ProductLogistic(), b'{"1": 1}', "together"),
    (None, None, "requires a model or saved predictions"),
])
def test_xor_requires_one_target_before_scoring(model, predictions, reason):
    scorer = Accuracy()
    scorer.evaluate = Mock(wraps=scorer.evaluate)
    with pytest.raises(ValueError, match=reason):
        evaluate(scorer, {}, Context([sample(1)]), model, predictions=predictions)
    scorer.evaluate.assert_not_called()


@pytest.mark.parametrize("report", [{}, {"complete": 0}])
def test_xor_evaluation_requires_an_explicit_boolean_completion(report):
    scorer = Accuracy()
    scorer.evaluate = Mock(return_value=report)
    with pytest.raises(ValueError, match="complete"):
        evaluate(scorer, {}, Context([sample(1)]), predictions=b'{"1": 1}')


@pytest.mark.parametrize(("missing", "minimum", "complete"), [
    ("104", None, False), ("104", 95, True), ("105", 95, True), (None, None, True),
], ids=["incomplete", "95-without-104", "95-without-105", "corrected"])
def test_xor_prediction_coverage_uses_the_measured_ids_and_required_count(missing, minimum, complete):
    samples = [sample(i) for i in range(100, 196)]
    context = Context(samples)
    predictions = {s.sample_id: s.metadata["label"] for s in samples}
    if missing is not None:
        del predictions[missing]
    predictions["other"] = 0
    result = evaluate(
        Accuracy(on_error="retry", max_retries=7, min_count=minimum), {}, context,
        predictions=json.dumps(predictions).encode(),
    )
    expected_ids = [s.sample_id for s in samples if s.sample_id != missing]
    assert result["planned_count"] == 96
    assert result["correct"] == result["count"] == len(expected_ids)
    assert result["accuracy"] == 1.0 and result["provisional"] is (not complete)
    assert result["extra_prediction_count"] == 1
    assert result["excluded_count"] == 0
    if missing is None:
        assert result["failed"] == [] and result["failed_count"] == 0
    else:
        assert result["failed_count"] == 1
        failure, = result["failed"]
        assert (failure["sample_id"], failure["attempts"]) == (missing, 1)
        assert missing in failure["reason"]
    assert result["complete"] is complete
    assert result["min_count"] == (96 if minimum is None else 95)
    assert result["sample_ids"] == list(context.results) == expected_ids
    assert context.aggregates["accuracy"] == (1.0, not complete, expected_ids)


@pytest.mark.parametrize("content", [b"invalid", b'{"1": 0,"1": 1}', b"[]", b'{"extra":NaN}'])
def test_malformed_prediction_file_fails_before_scoring(content):
    context = Context([sample(1)])
    with pytest.raises(ValueError):
        Accuracy().evaluate({}, context, None, predictions=content)
    assert not context.results and not context.aggregates


def test_frozen_evaluation_records_conditions_from_the_actual_transform_call(workspace):
    root, source = workspace
    (source / "measurement_fixture.py").write_text('''
import random
import numpy as np
from automl.model import Model
from automl.transform import Transform, TransformResult

class Jitter(Transform):
    reproduction_schema = "offset-and-call"

    def __init__(self):
        self.calls = 0

    def apply(self, data, *, reproduction=None):
        if reproduction is None:
            self.calls += 1
            sign = 1 if self.calls % 2 else -1
            reproduction = {"offset": sign * random.randint(2, 9), "call": self.calls}
        offset = reproduction["offset"]
        return TransformResult([[first + offset, second] for first, second in data], reproduction)

class Sign(Model):
    def state_dict(self):
        return {"threshold": 0}

    def load_state_dict(self, state):
        if state != {"threshold": 0}:
            raise ValueError("invalid threshold state")

    def update(self, features, labels, rate):
        return 0.5

    def predict(self, features):
        return (np.asarray(features)[:, 0] > 0).astype(int)
''')
    (source / "measured.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "components": {
            "model": {"implementation": "measurement_fixture.Sign", "settings": {}},
            "transform": {"implementation": "measurement_fixture.Jitter", "settings": {}},
            "trainer": {"settings": {"rounds": 1}},
        },
    }))
    experiment = Experiment(root, source=source)
    run = experiment.start(experiment.branch(), "measured.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "succeeded", status

    reopened = Experiment(root, source=source, read_only=True)
    evaluation, = [item for item in reopened.list_evaluations(run, limit=10)["evaluations"]
                   if item["conditions"]["component"] == "evaluator"]
    version = evaluation["opened_versions"]["dataset"]
    eid = evaluation["evaluation_id"]
    rows = reopened.read_results(run, eid, limit=10)["results"]
    assert [row["result_id"] for row in rows] == ["test/0", "test/1", "test/2", "test/3"]
    correct = 0
    for index, (row, first, label) in enumerate(zip(rows, [1.1, 1, -1.1, -1], [0, 1, 1, 0]), 1):
        stage, = row["transform_stages"]
        assert stage["component"] == {"name": "transform", "implementation": "measurement_fixture.Jitter",
                                      "settings": {}, "source_id": status["source_id"],
                                      "reproduction_schema": "offset-and-call"}
        assert stage["input"] == {"kind": "dataset_batch", "component": "dataset", "dataset_version": version,
                                  "sample_ids": [row["result_id"]]}
        assert stage["applied"] is True and stage["reproduction"]["call"] == index
        offset = stage["reproduction"]["offset"]
        assert 2 <= abs(offset) <= 9
        predicted = int(first + offset > 0)
        assert row["value"] == {"label": label, "prediction": predicted, "correct": predicted == label, "attempts": 1}
        correct += predicted == label
    assert reopened.get_aggregate(run, eid, "error_rate")["value"] == (4 - correct) / 4


def test_retry_model_but_propagate_result_storage_failure():
    class Model:
        calls = 0

        def predict(self, features):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient read failure")
            return np.array([1])

    context = Context([sample(0), sample(1)])
    model = Model()
    result = evaluate(ErrorRate(on_error="retry", max_retries=2), {}, context, model)
    assert model.calls == 3
    assert result["complete"] and result["error_rate"] == 0.5
    assert context.results["0"][1]["attempts"] == 2
    assert context.results["1"][1]["attempts"] == 1
    assert context.aggregates["error_rate"] == (0.5, False, ["0", "1"])

    class BrokenStore(Context):
        def record_result(self, *args):
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        Accuracy(on_error="retry").evaluate({}, BrokenStore([sample(1)]), model)
    assert model.calls == 4


def test_stop_after_a_prediction_error_prevents_retry_and_preserves_the_first_result():
    context = Context([sample(0), sample(1)])
    model = Mock()
    model.predict.side_effect = [np.array([0]), RuntimeError("transient read failure")]
    context.stop_requested = lambda: model.predict.call_count == 2
    with pytest.raises(Interrupted, match="XOR evaluation interrupted"):
        evaluate(Accuracy(on_error="retry", max_retries=2), {}, context, model)
    assert model.predict.call_count == 2
    assert list(context.results) == ["0"] and context.results["0"][1]["correct"]
    assert context.aggregates == {}


@pytest.mark.parametrize(("policy", "attempts", "included", "excluded"), [
    ("abort", 1, ["a"], ["c"]),
    ("continue", 1, ["a", "c"], []),
    ("retry", 3, ["a", "c"], []),
])
def test_scoring_policy_for_a_persistent_prediction_failure(policy, attempts, included, excluded):
    samples = [Sample("a", [1, 1], {"label": 0}), Sample("b", [1, -1], {"label": 1}),
               Sample("c", [-1, 1], {"label": 1})]
    context = Context(samples)
    calls = []

    class FailsOnSecondPoint(ProductLogistic):
        def predict(self, features):
            point = tuple(features[0])
            calls.append(point)
            if point == (1, -1):
                raise ValueError("unreadable XOR point")
            return super().predict(features)

    scorer = Accuracy(on_error=policy, max_retries=2)
    result = evaluate(scorer, {}, context, FailsOnSecondPoint(weight=-1))
    assert calls == [(1, 1)] + [(1, -1)] * attempts + ([] if excluded else [(-1, 1)])
    assert result["failed"] == [{"sample_id": "b", "reason": "unreadable XOR point", "attempts": attempts}]
    assert [row["sample_id"] for row in result["excluded"]] == excluded
    assert result["sample_ids"] == list(context.results) == included
    assert result["complete"] is False and context.aggregates["accuracy"] == (1.0, True, included)


def test_abort_excludes_unattempted_samples_from_the_score():
    context = Context([sample(0), sample(1), sample(2)])
    result = Accuracy(on_error="abort").evaluate({}, context, None, predictions=b'{"0":1,"2":0}')
    assert result["sample_ids"] == ["0"]
    assert result["accuracy"] == 0.0 and result["provisional"]
    assert result["failed"][0]["sample_id"] == "1"
    assert result["excluded"][0]["sample_id"] == "2"
    assert result["extra_prediction_count"] == 0


@pytest.mark.parametrize("scorer_type", [Accuracy, ErrorRate])
@pytest.mark.parametrize("size", [0, 2], ids=["empty-split", "all-predictions-missing"])
def test_no_measured_xor_samples_produce_a_null_provisional_metric(scorer_type, size):
    context = Context([sample(i) for i in range(size)])
    scorer = scorer_type(on_error="continue")
    result = evaluate(scorer, {}, context, predictions=b"{}")
    assert result["planned_count"] == result["failed_count"] == size
    assert result["count"] == result["correct"] == 0
    assert result["sample_ids"] == [] and context.results == {}
    assert (result[scorer.metric], result["complete"], result["provisional"]) == (None, False, True)
    assert context.aggregates[scorer.metric] == (None, True, [])
