"""Admission, recovery, and evaluation history with the four-point XOR task."""

import json
import math

import pytest
import yaml

from automl.experiment import Experiment, ExperimentError
from automl.mlflow import _metrics


@pytest.mark.parametrize(("override", "code", "detail", "value"), [
    ({"plan": ["evaluate", "train"]}, "invalid_config", "field", "plan"),
    ({"plan": ["train"], "components": {"trainer": {"implementation": "automl.transform.Identity"}}},
     "invalid_config", "component", "trainer"),
    ({"components": {"model": {"implementation": "examples.xor.components.model.Unavailable"}}},
     "invalid_config", "implementation", "examples.xor.components.model.Unavailable"),
    ({"plan": ["evaluate"]}, "invalid_request", "component", "evaluator"),
])
def test_rejected_xor_plan_identifies_the_problem_without_admitting_a_run(workspace, override, code, detail, value):
    root, source = workspace
    experiment = Experiment(root, source=source)
    branch = experiment.branch()
    (source / "invalid.yaml").write_text(yaml.safe_dump({"extends": "fast.yaml", **override}))
    with pytest.raises(ExperimentError) as rejected:
        experiment.start(branch, "invalid.yaml")
    assert rejected.value.code == code
    assert rejected.value.details[detail] == value
    assert experiment.history()["runs"] == []


def test_failed_partial_initialization_can_be_retried_on_the_untrained_branch(workspace):
    root, source = workspace
    experiment = Experiment(root, source=source)
    parent = experiment.start(experiment.branch(), "fast.yaml")
    assert experiment.wait(parent, timeout=60)["status"] == "succeeded"
    checkpoint = max((a for a in experiment.history(parent)["artifacts"] if a["kind"] == "checkpoint"),
                     key=lambda a: a["order"])["id"]
    branch = experiment.branch(parent, checkpoint=checkpoint)
    request = dict(branch=branch, config="fast.yaml", initialize=checkpoint,
                   retain=["weight", "missing"], request_id="bad-retain")
    run = experiment.start(**request)
    failed = experiment.wait(run, timeout=60)
    assert failed["status"] == "failed" and not failed["training_started"], failed
    assert failed["stages"] == {"train": "failed", "evaluate": "skipped"}
    assert "missing" in failed["stage_reasons"]["train"]
    assert experiment.start(**request) == run
    assert experiment.list_evaluations(run, limit=1)["evaluations"] == []
    assert {a["kind"] for a in experiment.history(run)["artifacts"]}.isdisjoint({"start_state", "checkpoint"})

    retry = experiment.start(branch, "fast.yaml", initialize=checkpoint, retain=["weight"], request_id="good-retain")
    status = experiment.wait(retry, timeout=60)
    assert status["status"] == "succeeded" and status["initial_checkpoint"] == checkpoint, status
    initialized, = (e["payload"] for e in experiment.history(retry)["events"] if e["kind"] == "model_initialized")
    assert initialized["retained"] == ["weight"] and initialized["initialized"] == ["bias"]


def test_bad_worker_exit_preserves_successful_xor_stages(worker_workspace):
    root, source = worker_workspace
    (source / "bad-exit.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "components": {"trainer": {"implementation": "worker_cases.BadWorkerExit",
            "settings": {"rounds": 1, "save_every": 1, "selection_metric": "error_rate"}}},
    }))
    experiment = Experiment(root, source=source)
    run = experiment.start(experiment.branch(), "bad-exit.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["stages"] == {"train": "succeeded", "evaluate": "succeeded"}, status
    assert status["status"] == "failed" and status["error"]["code"] == "execution_failed"
    assert status["error"]["details"]["exit_code"] == 7
    validation, test = experiment.list_evaluations(run, limit=2)["evaluations"]
    assert validation["complete"] and test["complete"]
    checkpoint, = (a for a in experiment.history(run)["artifacts"] if a["kind"] == "checkpoint")
    assert test["target"]["checkpoint_id"] == checkpoint["id"]


def test_tracking_exports_new_xor_loss_and_distinguishes_provisional_scores(worker_workspace):
    root, source = worker_workspace
    (source / "provisional.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "components": {"evaluator": {"implementation": "worker_cases.InterimErrorRate"}},
    }))
    experiment = Experiment(root, source=source)
    run = experiment.start(experiment.branch(), "provisional.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "succeeded", status.get("worker_error") or status.get("error") or status
    events = experiment.tracking_snapshot(run)["events"]
    first, second = (e for e in events if e["kind"] == "training_progress")
    second["payload"]["split"] = "train"  # Optional, nonnumeric progress metadata.
    points = [(name, value, step) for name, value, _, step in _metrics(events, after=first["id"])]
    assert [(value, step) for name, value, step in points if name == "train.loss"] == [
        (second["payload"]["loss"], 2)]
    assert [(value, step) for name, value, step in points if name == "eval.validation.error_rate.validation"] == [
        (0.0, 1), (0.0, 2)]
    assert [value for name, value, _ in points if name == "provisional.test.first_error_rate.evaluator"] == [0.0]
    assert [value for name, value, _ in points if name == "eval.test.error_rate.evaluator"] == [0.0]
    assert len(points) == 5


@pytest.fixture
def incomplete_xor_evaluation(worker_workspace):
    root, source = worker_workspace
    experiment = Experiment(root, source=source)
    (source / "predict.yaml").write_text(yaml.safe_dump({"extends": "fast.yaml", "plan": ["evaluate"]}))
    # test/1 is wrong and the final test/3 prediction is missing.
    (source / "xor.json").write_text(json.dumps({"test/0": 0, "test/1": 0, "test/2": 1}))
    run = experiment.start(experiment.branch(), "predict.yaml", predictions="xor.json")
    assert experiment.wait(run, timeout=60)["status"] == "failed"
    original, = experiment.list_evaluations(run, limit=1)["evaluations"]
    assert original["complete"] is False and original["result"]["sample_ids"] == ["test/0", "test/1", "test/2"]
    return experiment, run, original["evaluation_id"]


def test_xor_result_pages_can_retry_after_invalid_limits_or_positions(incomplete_xor_evaluation):
    experiment, run, eid = incomplete_xor_evaluation
    first = experiment.read_results(run, eid, limit=1)
    assert [r["result_id"] for r in first["results"]] == ["test/0"]
    cursor = first["next_cursor"]
    assert cursor and first["evaluation_state"] == "failed"
    for limit in (0, True, 1.5):
        with pytest.raises(ExperimentError) as invalid:
            experiment.read_results(run, eid, cursor=cursor, limit=limit)
        assert invalid.value.code == "invalid_request"
    with pytest.raises(ExperimentError) as oversized:
        experiment.read_results(run, eid, cursor=cursor, limit=2**31)
    assert oversized.value.code == "invalid_request" and 1 <= oversized.value.details["max_limit"] < 2**31
    with pytest.raises(ExperimentError) as conflict:
        experiment.read_results(run, eid, cursor=cursor, after="test/0", limit=1)
    assert conflict.value.code == "invalid_request"
    with pytest.raises(ExperimentError) as missing:
        experiment.read_results(run, eid, after="test/3", limit=1)
    assert missing.value.code == "not_found" and missing.value.details["result_id"] == "test/3"

    rest = experiment.read_results(run, eid, cursor=cursor, limit=2)
    assert [r["result_id"] for r in rest["results"]] == ["test/1", "test/2"]
    assert rest["next_cursor"] is None and rest["evaluation_state"] == "failed"
    assert rest == experiment.read_results(run, eid, after="test/0", limit=2)


def test_reaggregate_confirmed_predictions_without_a_model_or_new_measurements(incomplete_xor_evaluation):
    experiment, run, eid = incomplete_xor_evaluation
    before = experiment.get_aggregate(run, eid, "error_rate")
    expected = 1 / 3
    assert math.isfinite(expected) and math.isfinite(before["value"])
    assert before["provisional"] and before["value"] == pytest.approx(expected)

    subset = ["test/2", "test/1"]
    (experiment.source / "subset.yaml").write_text(yaml.safe_dump({
        "plan": ["evaluate"], "components": {"evaluator": {"implementation": "worker_cases.SavedAccuracy",
            "settings": {"run": run, "evaluation": eid, "sample_ids": subset}}},
    }))
    derived = experiment.start(experiment.branch(), "subset.yaml")
    status = experiment.wait(derived, timeout=60)
    assert status["status"] == "succeeded", status
    evaluation, = experiment.list_evaluations(derived, limit=1)["evaluations"]
    new_id = evaluation["evaluation_id"]
    assert evaluation["source_evaluations"] == [{"relation": "reaggregation", "run_id": run, "evaluation_id": eid}]
    assert experiment.get_evaluation(derived, new_id)["result_count"] == 0
    assert experiment.read_results(derived, new_id, limit=1) == {
        "results": [], "evaluation_state": "succeeded", "next_cursor": None}
    result = experiment.get_aggregate(derived, new_id, "accuracy")
    assert result["value"] == 0.5 and result["provisional"] is False
    inputs = experiment.read_aggregate_inputs(derived, new_id, "accuracy", limit=2)["inputs"]
    assert [(r["run_id"], r["evaluation_id"], r["result_id"]) for r in inputs] == [
        (run, eid, sample_id) for sample_id in subset]
    assert experiment.get_aggregate(run, eid, "error_rate") == before
