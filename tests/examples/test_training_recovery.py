"""Safe stops and checkpoint selection through the public Experiment API."""

import json

import pytest
import yaml

from automl.experiment import ExperimentError


def training_config(experiment, task, trainer=None):
    configs = {
        "xor": ("xor/inline", {"rounds": 4, "save_every": 2, "batch_size": 4,
                               "selection_metric": "error_rate", "minimize": True}),
        "classifier": ("mnist/classifier/train", {"epochs": 3, "limit": 4, "batch_size": 4}),
        "gan": ("mnist/gan/train", {"steps": 4, "save_every": 2, "train_limit": 2, "batch_size": 3}),
    }
    base, settings = configs[task]
    components = {"trainer": {"settings": settings}}
    if trainer:
        components["trainer"]["implementation"] = f"recovery_cases.{trainer}"
    if task != "xor":
        components["dataset"] = {"settings": {"validation_size": 4}}
    if task == "gan":
        components["validation"] = {"settings": {"count": 3}}
        components["evaluator"] = {"settings": {"count": 4}}
    name = f"{trainer or task}.yaml"
    (experiment.source / name).write_text(yaml.safe_dump({
        "extends": f"configs/examples/{base}.yaml", "components": components,
    }))
    return name


def batch_event(experiment, after, *, stop=True, fail_save=False):
    (experiment.source / "batch-event.json").write_text(json.dumps({
        "after": after, "stop": stop, "fail_save": fail_save,
    }))


@pytest.mark.parametrize(("task", "trainer", "unit", "after", "previous"), [
    ("xor", "ControlledXor", "rounds", 0, 0),
    ("xor", "ControlledXor", "rounds", 3, 2),
    ("classifier", "ControlledClassifier", "epoch", 0, 0),
    ("classifier", "ControlledClassifier", "epoch", 2, 1),
    ("gan", "ControlledGAN", "step", 0, 0),
    ("gan", "ControlledGAN", "step", 2, 0),
    ("gan", "ControlledGAN", "step", 3, 2),
    ("gan", "ControlledGAN", "step", 4, 2),
], ids=["xor-initial", "xor-between-saves", "classifier-initial", "classifier-validation",
        "gan-initial", "gan-first-scheduled-save", "gan-between-saves", "gan-last-update"])
def test_failed_stop_save_preserves_interruption_and_last_commit(
        recovery_experiment, task, trainer, unit, after, previous):
    experiment = recovery_experiment
    batch_event(experiment, after, fail_save=True)
    branch = experiment.branch()
    run = experiment.start(branch, training_config(experiment, task, trainer))
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "interrupted", status["stage_reasons"]
    assert status["stages"] == {"train": "interrupted", "evaluate": "skipped"}
    assert "stop" in status["stage_reasons"]["train"].lower()
    assert status["stage_reasons"]["evaluate"] == "前段の学習が中断されたため"

    history = experiment.history(run)
    failure, = (e["payload"] for e in history["events"] if e["kind"] == "checkpoint_failed")
    assert failure["progress"] == {unit: after}
    assert "test checkpoint device is full" in failure["reason"]
    checkpoints = [a for a in history["artifacts"] if a["kind"] == "checkpoint"]
    records = experiment.training_usage(run)["records"]
    assert [r["committed"] for r in records] == [True] * previous + [False] * (after - previous)
    if previous:
        retained, = checkpoints
        assert retained["details"]["progress"] == {unit: previous}
        assert status["resume_checkpoint_available"] == retained["id"]
        assert experiment.training_usage(run, checkpoint=retained["id"])["records"] == records[:previous]
        resumed = experiment.resume(branch)
        outcome = experiment.wait(resumed, timeout=60)
        assert outcome["status"] == "succeeded", outcome
        assert (outcome["resume_from"], outcome["resume_checkpoint"]) == (run, retained["id"])
    else:
        assert checkpoints == []
        assert status.get("resume_checkpoint_available") is None
        assert "No usable checkpoint" in status["resume_reason"]
        with pytest.raises(ExperimentError, match="No usable checkpoint") as rejected:
            experiment.resume(branch)
        assert rejected.value.code == "invalid_request"
        assert [r["id"] for r in experiment.history()["runs"]] == [run]


@pytest.mark.parametrize(("task", "trainer", "unit", "after", "previous"), [
    ("xor", "ControlledXor", "rounds", 4, 2),
    ("classifier", "ControlledClassifier", "epoch", 3, 2),
    ("gan", "ControlledGAN", "step", 4, 2),
], ids=["xor", "classifier", "gan"])
def test_required_final_save_failure_fails_training(recovery_experiment, task, trainer, unit, after, previous):
    experiment = recovery_experiment
    batch_event(experiment, after, stop=False, fail_save=True)
    branch = experiment.branch()
    run = experiment.start(branch, training_config(experiment, task, trainer))
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "failed", status["stage_reasons"]
    assert status["stages"] == {"train": "failed", "evaluate": "skipped"}
    assert "test checkpoint device is full" in status["stage_reasons"]["train"]
    history = experiment.history(run)
    failure, = (e["payload"] for e in history["events"] if e["kind"] == "checkpoint_failed")
    assert failure["progress"] == {unit: after} and failure["reason"] == status["stage_reasons"]["train"]
    latest = max((a for a in history["artifacts"] if a["kind"] == "checkpoint"), key=lambda a: a["order"])
    assert latest["details"]["progress"] == {unit: previous}
    resumed = experiment.resume(branch)
    outcome = experiment.wait(resumed, timeout=60)
    assert outcome["status"] == "succeeded", outcome
    assert (outcome["resume_from"], outcome["resume_checkpoint"]) == (run, latest["id"])


@pytest.mark.parametrize("after", [0, 2, 3, 4], ids=["before-first-update", "at-scheduled-save", "between-saves",
                                                      "at-last-update"])
def test_stopped_gan_resumes_the_same_batches_noise_and_model_states(recovery_experiment, after):
    experiment = recovery_experiment
    reference = experiment.start(experiment.branch(), training_config(experiment, "gan"))
    expected = experiment.wait(reference, timeout=60)
    assert expected["status"] == "succeeded", expected

    batch_event(experiment, after)
    branch = experiment.branch()
    stopped = experiment.start(branch, training_config(experiment, "gan", "ControlledGAN"))
    status = experiment.wait(stopped, timeout=60)
    assert status["status"] == "interrupted" and status["stages"] == {"train": "interrupted", "evaluate": "skipped"}
    assert status["stage_reasons"]["train"] == "GAN stopped between updates"
    points = [a for a in experiment.history(stopped)["artifacts"] if a["kind"] == "checkpoint"]
    assert [a["order"] for a in points] == ([2, after] if after > 2 else [after])
    boundary = points[-1]
    assert status["resume_checkpoint_available"] == boundary["id"]
    assert boundary["details"]["progress"] == {"step": after}
    assert boundary["details"]["model_names"] == ["discriminator", "generator"]
    assert boundary["details"]["usage_range"] == after

    resumed = experiment.resume(branch)
    outcome = experiment.wait(resumed, timeout=60)
    assert outcome["status"] == "succeeded", outcome
    assert (outcome["resume_from"], outcome["resume_checkpoint"]) == (stopped, boundary["id"])

    def draws(run):
        records = experiment.training_usage(run)["records"]
        return [(r["batch_id"], r["sample_ids"], r["details"]["noise_seed"]) for r in records]

    expected_draws = draws(reference)
    assert len(expected_draws) == 4
    assert draws(stopped) == expected_draws[:after]
    assert draws(resumed) == expected_draws[after:]

    def evaluated_state(run):
        validation, test = experiment.list_evaluations(run, limit=2)["evaluations"]
        final = test["target"]["checkpoint_id"]
        assert final == validation["target"]["checkpoint_id"]
        point, = (a for a in experiment.history(run)["artifacts"] if a["id"] == final)
        return point["files"]["states"]["sha256"], test["result"]["discriminator_loss"]

    assert evaluated_state(resumed) == evaluated_state(reference)


@pytest.mark.parametrize(("task", "trainer", "reason"), [
    ("classifier", "PendingBeforeFirstEpoch", "invalid epoch or validation state"),
    ("gan", "MissingGANNoiseState", "invalid random generator state"),
])
def test_explicit_mnist_resume_rejects_bad_state_and_latest_uses_the_previous_point(
        recovery_experiment, task, trainer, reason):
    experiment = recovery_experiment
    branch = experiment.branch()
    run = experiment.start(branch, training_config(experiment, task, trainer))
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "succeeded", status
    points = sorted((a for a in experiment.history(run)["artifacts"] if a["kind"] == "checkpoint"),
                    key=lambda a: a["order"])
    valid, invalid = points[-2:]
    with pytest.raises(ExperimentError, match=reason) as rejected:
        experiment.resume(branch, checkpoint=invalid["id"])
    assert rejected.value.code == "invalid_request" and rejected.value.details["component"] == "trainer"
    assert [r["id"] for r in experiment.history()["runs"]] == [run]

    resumed = experiment.resume(branch)
    outcome = experiment.wait(resumed, timeout=60)
    assert outcome["status"] == "succeeded", outcome
    assert (outcome["resume_from"], outcome["resume_checkpoint"]) == (run, valid["id"])
    selection, = (e["payload"] for e in experiment.history(resumed)["events"] if e["kind"] == "recovery_selected")
    excluded, = selection["excluded"]
    assert excluded["checkpoint_id"] == invalid["id"] and reason in excluded["reason"]
    assert selection["selected"] == valid["id"]


@pytest.mark.parametrize(("task", "evaluator", "settings"), [
    ("classifier", "StoppingAccuracy", {"split": "test", "limit": 4, "save_predictions": True}),
    ("gan", "StoppingAdversarialEvaluation", {"split": "test", "count": 4, "seed": 12}),
], ids=["classifier", "gan"])
def test_stop_during_final_mnist_evaluation_keeps_only_confirmed_measurements(
        recovery_experiment, task, evaluator, settings):
    experiment = recovery_experiment
    config = training_config(experiment, task)
    (experiment.source / "stop-evaluation.yaml").write_text(yaml.safe_dump({
        "extends": config,
        "components": {"evaluator": {"implementation": f"recovery_cases.{evaluator}", "settings": settings}},
    }))
    branch = experiment.branch()
    run = experiment.start(branch, "stop-evaluation.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "interrupted", status["stage_reasons"]
    assert status["stages"] == {"train": "succeeded", "evaluate": "interrupted"}
    evaluation, = (e for e in experiment.list_evaluations(run, limit=10)["evaluations"]
                   if e["conditions"]["split"] == "test")
    eid = evaluation["evaluation_id"]
    stopped = experiment.get_evaluation(run, eid)
    assert (stopped["state"], stopped["complete"], stopped["result_count"]) == ("interrupted", None, 2)
    assert stopped["reason"] == status["stage_reasons"]["evaluate"]
    page = experiment.read_results(run, eid, limit=4)
    measurements = page["results"]
    assert page["next_cursor"] is None and [r["result_id"] for r in measurements] == ["test/0", "test/1"]
    assert experiment.list_aggregates(run, eid, limit=1)["aggregates"] == []

    checkpoint = stopped["target"]["checkpoint_id"]
    (experiment.source / "retry-evaluation.yaml").write_text(yaml.safe_dump({
        "extends": f"configs/examples/mnist/{task}/evaluate.yaml",
        "components": {"evaluator": {"settings": settings}},
    }))
    retried = experiment.start(branch, "retry-evaluation.yaml", evaluate=checkpoint)
    outcome = experiment.wait(retried, timeout=60)
    assert outcome["stages"] == {"evaluate": "succeeded"}, outcome
    finished, = experiment.list_evaluations(retried, limit=1)["evaluations"]
    assert finished["target"]["checkpoint_id"] == checkpoint and finished["complete"] is True
    repeated = experiment.read_results(retried, finished["evaluation_id"], limit=4)["results"]
    assert [r["result_id"] for r in repeated] == [f"test/{i}" for i in range(4)]
    assert [(r["target"], r["value"]) for r in measurements] == [(r["target"], r["value"]) for r in repeated[:2]]
    assert experiment.get_evaluation(run, eid) == stopped
