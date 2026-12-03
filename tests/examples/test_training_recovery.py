"""Safe stops and checkpoint selection through the public Experiment API."""

import json

import pytest
import yaml

from automl.experiment import Experiment, ExperimentError


@pytest.fixture
def historical_checkpoints(tmp_path):
    source = tmp_path / 'project'
    source.mkdir()
    (source / 'historical.py').write_text('''
from automl.experiment.runtime import Interrupted
from automl.model import Model
from automl.trainer import Trainer

class Counter(Model):
    def __init__(self):
        self.value = 0

    def state_dict(self):
        return {'value': self.value}

    def load_state_dict(self, state):
        self.value = state['value']

class HistoricalSave(Trainer):
    supports_resume = True

    def __init__(self, count):
        self.count = count

    def validate_checkpoint(self, training_state, progress):
        # Model an older writer that stored structurally sound but unusable states.
        pass

    def validate_resume(self, training_state, progress):
        if training_state.get('counter') != progress['step']:
            raise ValueError('checkpoint counter differs from progress')

    def train(self, components, context, *, start_method):
        model = context.prepare_model(components)
        if start_method == 'resume':
            initial = context.initial_states()
            assert initial['training'] == {'counter': 1} and model.value == 1
            context.start_training(model.state_dict(), initial['training'], initial['progress'])
            return {'usage_range': 0, 'restored_value': model.value}
        context.start_training(model.state_dict(), {'counter': 0}, {'step': 0})
        for step in range(1, self.count + 1):
            model.value = step
            context.save_checkpoint(model_state=model.state_dict(), progress={'step': step},
                                    training_state={'counter': 1} if step == 1 else {}, usage_range=0)
        raise Interrupted('safe update boundary')
''')
    experiment = Experiment(tmp_path / 'data/mock/store', source=source)

    def run_checkpoints(count):
        config = {'plan': ['train'], 'components': {'model': {'implementation': 'historical.Counter'},
                    'trainer': {'implementation': 'historical.HistoricalSave', 'settings': {'count': count}}}}
        (source / 'history.yaml').write_text(yaml.safe_dump(config))
        branch = experiment.branch()
        run = experiment.start(branch, 'history.yaml')
        status = experiment.wait(run, timeout=60)
        assert status['status'] == 'interrupted', status
        points = [a for a in experiment.history(run)['artifacts'] if a['kind'] == 'checkpoint']
        assert [item['details']['progress'] for item in points] == [{'step': n} for n in range(1, count + 1)]
        assert status['resume_availability'] == {'state': 'candidate_unverified', 'checkpoint_id': points[-1]['id']}
        return branch, run, points

    return experiment, run_checkpoints


def test_status_reports_only_the_checkpoint_verified_by_the_resume_path(historical_checkpoints, monkeypatch):
    experiment, run_checkpoints = historical_checkpoints
    branch, run, (usable, rejected) = run_checkpoints(2)
    with monkeypatch.context() as interruption:
        from automl.experiment import api

        def stop_validation(*args, **kwargs):
            raise KeyboardInterrupt

        interruption.setattr(api, 'validate_config', stop_validation)
        assert experiment.status(run, verify_resume=True)['resume_availability']['state'] == 'search_incomplete'
        with pytest.raises(ExperimentError) as error:
            experiment.resume(branch)
        assert error.value.code == 'search_incomplete'
    assert 'resume_checkpoint_available' not in experiment.status(run)
    checked = experiment.status(run, verify_resume=True)
    assert checked['resume_checkpoint_available'] == usable['id']
    report = checked['resume_availability']
    assert (report['state'], report['checkpoint_id']) == ('restore_verified', usable['id'])
    assert [(e['checkpoint_id'], 'checkpoint counter differs' in e['reason']) for e in report['excluded']] == [
        (rejected['id'], True),
    ]
    assert [r['id'] for r in experiment.history()['runs']] == [run]
    resumed = experiment.resume(branch)
    outcome = experiment.wait(resumed, timeout=60)
    assert (outcome['status'], outcome['resume_checkpoint']) == ('succeeded', usable['id']), outcome

    experiment.delete_checkpoint(usable['id'])
    unavailable = experiment.status(run, verify_resume=True)
    assert unavailable['resume_availability']['state'] == 'unusable'
    assert 'resume_checkpoint_available' not in unavailable


def test_resume_can_reach_the_earliest_usable_candidate_beyond_32_rejections(historical_checkpoints):
    experiment, run_checkpoints = historical_checkpoints
    branch, original, points = run_checkpoints(34)
    resumed = experiment.resume(branch)
    outcome = experiment.wait(resumed, timeout=60)
    assert (outcome['status'], outcome['resume_from'], outcome['resume_checkpoint']) == (
        'succeeded', original, points[0]['id'],
    ), outcome
    recovered, = [e['payload'] for e in experiment.history(resumed)['events'] if e['kind'] == 'recovery_selected']
    assert recovered['selected'] == points[0]['id']
    assert [entry['checkpoint_id'] for entry in recovered['excluded']] == [point['id'] for point in points[:0:-1]]


def test_resumed_trainer_applies_only_the_unprocessed_async_result(historical_checkpoints):
    experiment, _ = historical_checkpoints
    (experiment.source / 'decision_resume.py').write_text('''
from automl.evaluator import Evaluator
from automl.experiment.runtime import Interrupted
from automl.trainer import Trainer

class CounterDelta(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        context.record_result('delta', context.progress, model.value)
        return {'complete': True, 'delta': model.value}

class ApplyBeforeOrAfterResume(Trainer):
    supports_resume = True

    def train(self, components, context, *, start_method):
        model = context.prepare_model(components)
        if start_method == 'resume':
            states = context.initial_states()
            continuation = states['training']
            context.start_training(model.state_dict(), continuation, states['progress'])
            for ref in continuation['received']:
                eid, source = ref['id'], ref['run']
                if eid in continuation['applied']:
                    continue
                report = context.history.get_evaluation(source, eid)
                context.evaluation_received(eid, source_run=source, progress={'step': 8})
                model.value += report['result']['delta']
                context.evaluation_applied(eid, source_run=source, progress={'step': 9})
                continuation['applied'].append(eid)
            point = context.save_checkpoint(model_state=model.state_dict(), training_state=continuation,
                                            progress={'step': 9}, usage_range=0)
            return {'usage_range': 0, 'required_checkpoint': point}

        model.value = 2
        continuation = {'received': [], 'applied': []}
        context.start_training(model.state_dict(), continuation, {'step': 1})
        for step in (3, 6):
            report = context.evaluate_async(components, model, progress={'step': step}).result(timeout=10)
            eid = report['evaluation_id']
            context.evaluation_received(eid, progress={'step': step + 1})
            continuation['received'].append({'id': eid, 'run': context.run_id})
            if step == 3:
                model.value += report['delta']
                context.evaluation_applied(eid, progress={'step': 5})
                continuation['applied'].append(eid)
        context.save_checkpoint(model_state=model.state_dict(), training_state=continuation,
                                progress={'step': 7}, usage_range=0)
        raise Interrupted('after receiving the second result')
''')
    config = {'plan': ['train'], 'components': {'model': {'implementation': 'historical.Counter'},
              'trainer': {'implementation': 'decision_resume.ApplyBeforeOrAfterResume'},
              'evaluator': {'implementation': 'decision_resume.CounterDelta'}}}
    (experiment.source / 'async.yaml').write_text(yaml.safe_dump(config))
    branch = experiment.branch()
    original = experiment.start(branch, 'async.yaml')
    outcome = experiment.wait(original, timeout=60)
    assert outcome['status'] == 'interrupted', outcome
    before = experiment.history(original)
    scores = experiment.list_evaluations(original, limit=2)['evaluations']
    assert [report['result']['delta'] for report in scores] == [2, 4]
    assert [report['target']['progress'] for report in scores] == [{'step': 3}, {'step': 6}]
    first, second = (report['evaluation_id'] for report in scores)
    assert [e['payload']['evaluation_id'] for e in before['events'] if e['kind'] == 'trainer_evaluation_applied'] == [first]

    reopened = Experiment(experiment.root, source=experiment.source, existing=True)
    resumed = reopened.resume(branch)
    outcome = reopened.wait(resumed, timeout=60)
    assert outcome['status'] == 'succeeded', outcome
    replayed = reopened.history(resumed)
    applied, = [e['payload'] for e in replayed['events'] if e['kind'] == 'trainer_evaluation_applied']
    assert (applied['source_run'], applied['evaluation_id'], applied['progress']) == (original, second, {'step': 9})
    final, = [a for a in replayed['artifacts'] if a['kind'] == 'checkpoint']
    from automl.experiment.state import decode_states

    state = decode_states((reopened.root / final['files']['states']['path']).read_bytes())
    assert state['models'] == {'model': {'value': 8}}
    assert state['training'] == {'applied': [first, second], 'received': [
        {'id': first, 'run': original}, {'id': second, 'run': original},
    ]}
    assert reopened.history(original) == before


def training_config(experiment, task, trainer=None):
    configs = {
        "xor": ("tests/examples/xor/legacy/inline.yaml", {
            "rounds": 4, "save_every": 2, "batch_size": 4, "selection_metric": "error_rate", "minimize": True,
        }),
        "classifier": ("configs/examples/mnist/classifier/train.yaml", {"epochs": 3, "limit": 4, "batch_size": 4}),
        "gan": ("configs/examples/mnist/gan/train.yaml", {
            "steps": 4, "save_every": 2, "train_limit": 2, "batch_size": 3,
        }),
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
        "extends": base, "components": components,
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
        assert status["resume_availability"] == {"state": "candidate_unverified", "checkpoint_id": retained["id"]}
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
    assert status["resume_availability"] == {"state": "candidate_unverified", "checkpoint_id": boundary["id"]}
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
    ("classifier", "LegacyPendingBeforeFirstEpoch", "invalid epoch or validation state"),
    ("gan", "LegacyMissingGANNoiseState", "invalid random generator state"),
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


@pytest.mark.parametrize(("task", "trainer", "unit", "last_good", "failure_progress", "reason"), [
    ("classifier", "PendingBeforeFirstEpoch", "epoch", 2, 0, "invalid epoch or validation state"),
    ("gan", "MissingGANNoiseState", "step", 2, 4, "invalid random generator state"),
])
def test_invalid_required_trainer_state_keeps_previous_checkpoint(
        recovery_experiment, task, trainer, unit, last_good, failure_progress, reason):
    exp = recovery_experiment
    branch = exp.branch()
    run = exp.start(branch, training_config(exp, task, trainer))
    status = exp.wait(run, timeout=60)
    assert status["status"] == "failed" and status["stages"] == {"train": "failed", "evaluate": "skipped"}
    assert reason in status["stage_reasons"]["train"]

    history = exp.history(run)
    failure, = (e["payload"] for e in history["events"] if e["kind"] == "checkpoint_failed")
    assert failure["progress"] == {unit: failure_progress}
    assert failure["state_error"]["code"] == "invalid_checkpoint"
    assert failure["state_error"]["details"]["component"] == "trainer"
    points = [a for a in history["artifacts"] if a["kind"] == "checkpoint"]
    assert max(p["order"] for p in points) == last_good
    assert [p for p in points if p["id"] == failure["checkpoint_id"]] == []
    assert {row["checkpoint_id"] for row in exp.training_usage(run)["commits"]} == {p["id"] for p in points}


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
