"""Exercise the public API and detached CLI workers against a transferable store."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch
import json
import os
import shutil
import subprocess
import sys
import time

import pytest
import yaml

from automl.experiment import Experiment, ExperimentError, engine


PROJECT = Path(__file__).resolve().parents[3]
INLINE = "tests/examples/xor/legacy/inline.yaml"
TERMINAL = {"succeeded", "failed", "interrupted"}


def wait(experiment, run, *, until=None, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        state = experiment.status(run, reconcile=True)
        if state["status"] in TERMINAL:
            return state
        if until and until():
            return experiment.status(run, reconcile=True)
        assert time.monotonic() < deadline, f"Run {run} did not reach the expected state: {state}"
        time.sleep(0.05)


def cli(root, source, *args, exit_code=0):
    proc = subprocess.run(
        [sys.executable, "-P", "-m", "automl.legacy_cli", "--root", str(root), *args],
        env={**os.environ, "PYTHONPATH": str(PROJECT / "src")},
        cwd=source, capture_output=True, text=True, timeout=90,
    )
    assert proc.returncode == exit_code, (proc.stdout, proc.stderr)
    return json.loads(proc.stdout or proc.stderr)


@pytest.mark.parametrize("second", ["A", "B"], ids=["same-request", "distinct-requests"])
def test_concurrent_public_admission_launches_one_worker(workspace, monkeypatch, second):
    root, source = workspace
    exp = Experiment(root, source=source)
    branch = exp.branch()

    # Both submitters have observed an empty branch before their validations.
    preparing = Barrier(2)
    prepare = exp._prepare
    def together(*args):
        preparing.wait(timeout=30)
        return prepare(*args)

    handed_off = Event()
    resume_launch = Event()
    launches = []
    launch = engine.launch

    def hold_launch(store, run, **options):
        launches.append(run)
        handed_off.set()
        assert resume_launch.wait(30)
        return launch(store, run, **options)

    monkeypatch.setattr(exp, "_prepare", together)
    monkeypatch.setattr(engine, "launch", hold_launch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [("A", pool.submit(exp.start, branch, "fast.yaml", request_id="A")),
                    (second, pool.submit(exp.start, branch, "fast.yaml", request_id=second))]
        try:
            assert handed_off.wait(30)
            # The receipt and branch reservation commit before launch. Keep the
            # worker at handoff so a slow competing request cannot miss it.
            with exp.store.transaction() as db:
                receipt, = db.execute("SELECT request_id FROM requests WHERE operation='start'").fetchall()
                winner = receipt["request_id"]
            run, = launches
            if second != "A":
                loser, = (future for request, future in requests if request != winner)
                with pytest.raises(ExperimentError) as busy:
                    loser.result(timeout=30)
                assert busy.value.code == "branch_busy" and busy.value.details["active_run_id"] == run
            # Also check ordered replays once the winner has been accepted.
            assert exp.start(branch, "fast.yaml", request_id=winner) == run
            with pytest.raises(ExperimentError) as busy:
                exp.start(branch, "fast.yaml", request_id="after-acceptance")
            assert busy.value.code == "branch_busy" and busy.value.details["active_run_id"] == run
            with pytest.raises(ExperimentError) as mismatch:
                exp.start(branch, INLINE, request_id=winner)
            assert mismatch.value.code == "invalid_request"
        finally:
            resume_launch.set()
        for request, future in requests:
            if request == winner:
                assert future.result(timeout=60) == run
    assert launches == [run]
    state = exp.wait(run, timeout=60)
    assert state["status"] == "succeeded", state["stage_reasons"]
    assert [r["id"] for r in exp.history(summary=True)["runs"]] == [run]
    events = exp.history(run)["events"]
    assert sum(e["kind"] == "run_accepted" for e in events) == 1
    assert sum(e["kind"] == "worker_started" for e in events) == 1


def test_preparation_failure_rechecks_accepted_start_receipt(workspace, monkeypatch):
    root, source = workspace
    slow = Experiment(root, source=source)
    concurrent = Experiment(root, source=source)
    branch = slow.branch()
    entered, release = Event(), Event()

    def prepare(*args):
        entered.set()
        assert release.wait(30)
        raise ExperimentError("invalid_config", "Input changed during preparation")

    monkeypatch.setattr(slow, "_prepare", prepare)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(slow.start, branch, "fast.yaml", request_id="same-request")
        try:
            assert entered.wait(30)
            winner = concurrent.start(branch, "fast.yaml", request_id="same-request")
        finally:
            release.set()
        assert future.result(timeout=30) == winner
    with pytest.raises(ExperimentError, match="different arguments"):
        slow.start(branch, INLINE, request_id="same-request")
    assert concurrent.wait(winner, timeout=60)["status"] == "succeeded"
    assert [run["id"] for run in concurrent.history(summary=True)["runs"]] == [winner]


def test_cancel_before_launch_then_retry_training(workspace):
    root, source = workspace
    exp = Experiment(root, source=source)
    branch = exp.branch(request_id="branch-request")
    assert exp.branch(request_id="branch-request") == branch
    original_launch = engine.launch

    def cancel_at_handoff(store, run, **kwargs):
        exp.stop(run)
        original_launch(store, run, **kwargs)

    with patch.object(engine, "launch", cancel_at_handoff):
        cancelled = exp.start(branch, "fast.yaml", request_id="cancel")
    assert exp.status(cancelled)["status"] == "interrupted"
    assert exp.start(branch, "fast.yaml", request_id="cancel") == cancelled
    retry = exp.start(branch, "fast.yaml", request_id="retry")
    state = wait(exp, retry)
    assert state["status"] == "succeeded", state.get("worker_error") or state.get("error")
    assert [r["id"] for r in exp.history(summary=True)["runs"]] == [cancelled, retry]
    with pytest.raises(ExperimentError) as conflict:
        exp.start(branch, INLINE, request_id="retry")
    assert conflict.value.code == "invalid_request"
    assert exp.verify()["issues"] == []


def test_fork_with_empty_retain_trains_the_csv_product_model_from_scratch(workspace):
    root, source = workspace
    (source / "one-round.yaml").write_text(yaml.safe_dump({
        "extends": "tests/examples/xor/legacy/train.yaml",
        "components": {"trainer": {"settings": {"rounds": 1}}},
    }))
    exp = Experiment(root, source=source)
    parent = exp.start(exp.branch(), "one-round.yaml")
    assert wait(exp, parent)["status"] == "succeeded"

    child = cli(root, source, "start", "tests/examples/xor/legacy/product_target.yaml", "--fork", parent,
                "--retain-none")["run_id"]
    with pytest.raises(ExperimentError, match="retain requires"):
        exp.start(exp.branch(), "fast.yaml", retain=[])
    status = wait(exp, child)
    assert status["status"] == "succeeded", status["stage_reasons"]
    assert status["origin_run"] == parent
    assert status["stage_reasons"]["train"] == "target_score_reached"
    history = exp.history(child)
    initialized, = (e["payload"] for e in history["events"] if e["kind"] == "model_initialized")
    assert initialized["retained"] == []
    assert initialized["initialized"] == ["bias", "weight"]
    checkpoint, = (a for a in history["artifacts"] if a["kind"] == "checkpoint")
    assert checkpoint["order"] == 1 and checkpoint["details"]["score"] == 1.0
    assert exp.verify(child)["ready"]


@pytest.fixture
def paused_xor_training(workspace):
    root, source = workspace
    # Gate only the first training process after a durable checkpoint. This
    # exercises the real stop request without racing a short XOR experiment.
    (source / "gated.py").write_text('''
import time
from examples.xor.components.learning import MiniBatch

class PauseAfterSave:
    def __init__(self, context):
        self.context = context

    def __getattr__(self, name):
        return getattr(self.context, name)

    def save_checkpoint(self, **kwargs):
        saved = self.context.save_checkpoint(**kwargs)
        if kwargs["order"] < 2:
            return saved
        deadline = time.monotonic() + 60
        while not self.context.stop_requested():
            if time.monotonic() > deadline:
                raise TimeoutError("test did not request stop")
            time.sleep(0.03)
        return saved

class GatedTrainer(MiniBatch):
    def train(self, components, context, *, start_method):
        if start_method == "new":
            context = PauseAfterSave(context)
        return super().train(components, context, start_method=start_method)
''')
    (source / "gated.yaml").write_text(yaml.safe_dump({
        "extends": INLINE,
        "components": {"trainer": {"implementation": "gated.GatedTrainer", "settings": {
            "rounds": 3, "save_every": 1, "selection_metric": "error_rate", "minimize": True,
        }}},
    }))
    exp = Experiment(root, source=source)
    branch = exp.branch()
    run = exp.start(branch, "gated.yaml")
    def checkpoints():
        return [a for a in exp.history(run)["artifacts"] if a["kind"] == "checkpoint"]

    try:
        state = wait(exp, run, until=lambda: len(checkpoints()) == 2)
        assert state["status"] == "running", state
        earlier, latest = sorted(checkpoints(), key=lambda a: a["order"])
        yield exp, branch, run, earlier, latest
    finally:
        if exp.status(run, reconcile=True)["status"] not in TERMINAL:
            exp.stop(run)
            wait(exp, run)


def test_stop_then_resume_from_the_saved_training_state(paused_xor_training):
    exp, branch, run, earlier, latest = paused_xor_training
    with pytest.raises(ExperimentError) as busy:
        exp.resume(branch)
    assert busy.value.code == "branch_busy"
    assert busy.value.details["active_run_id"] == run
    exp.stop(run)
    stopped = wait(exp, run)
    assert stopped["status"] == "interrupted", stopped
    assert stopped["stages"] == {"train": "interrupted", "evaluate": "skipped"}
    checkpoints = {a["id"] for a in exp.history(run)["artifacts"] if a["kind"] == "checkpoint"}
    assert checkpoints == {earlier["id"], latest["id"]}
    assert stopped["resume_availability"] == {"state": "candidate_unverified", "checkpoint_id": latest["id"]}
    assert exp.status(run, verify_resume=True)["resume_checkpoint_available"] == latest["id"]
    for _ in range(2):
        evaluation_run = exp.start(branch, evaluate=earlier["id"])
        evaluated = wait(exp, evaluation_run)
        assert evaluated["stages"] == {"evaluate": "succeeded"}, evaluated
        assert evaluated["initial_checkpoint"] == earlier["id"]

    # The worker and preflight for resume must use the saved project code.
    (exp.source / "gated.py").write_text("raise RuntimeError('live file must not be imported on resume')")
    resumed = exp.resume(branch, request_id="resume-request")
    final = wait(exp, resumed)
    assert final["status"] == "succeeded", final.get("worker_error") or final.get("error")
    assert final["resume_from"] == run
    assert final["resume_checkpoint"] == latest["id"]
    assert exp.resume(branch, request_id="resume-request") == resumed
    assert exp.verify(resumed)["ready"]


@pytest.mark.parametrize("damage", ["missing", "same-size-corruption"])
def test_stop_replaces_an_unusable_xor_checkpoint_at_the_same_round(paused_xor_training, damage):
    exp, branch, run, _, saved = paused_xor_training
    path = exp.root / saved["files"]["states"]["path"]
    original = path.read_bytes()
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))

    exp.stop(run)
    stopped = wait(exp, run)
    assert stopped["stages"] == {"train": "interrupted", "evaluate": "skipped"}, stopped
    replacement_id = exp.status(run, verify_resume=True)["resume_checkpoint_available"]
    assert replacement_id != saved["id"]
    replacement, = (a for a in exp.history(run)["artifacts"] if a["id"] == replacement_id)
    assert replacement["kind"] == "checkpoint" and replacement["details"] == saved["details"]
    assert (exp.root / replacement["files"]["states"]["path"]).read_bytes() == original
    resumed = exp.resume(branch)
    outcome = wait(exp, resumed)
    assert outcome["status"] == "succeeded" and outcome["resume_checkpoint"] == replacement_id, outcome


def test_cli_fork_backup_cursor_and_checkpoint_deletion(workspace):
    root, source = workspace
    branch = cli(root, source, "branch")["branch_id"]
    started = cli(root, source, "start", "fast.yaml", "--branch", branch, "--request-id", "start")
    run = started["run_id"]
    assert started == {"branch_id": branch, "run_id": run, "origin_run": None,
                       "origin_checkpoint": None, "initial_checkpoint": None}
    assert cli(root, source, "wait", run, "--timeout", "60")["status"] == "succeeded"
    exp = Experiment(root, source=source)
    artifacts = exp.history(run)["artifacts"]
    cp = max((a for a in artifacts if a["kind"] == "checkpoint"), key=lambda a: a["order"])["id"]

    def fork(_):
        return Experiment(root, source=source).start(config="fast.yaml", fork=cp, request_id="fork")

    with ThreadPoolExecutor(max_workers=2) as pool:
        child, duplicate = pool.map(fork, range(2))
    assert child == duplicate
    assert child["branch_id"] != branch
    state = wait(exp, child["run_id"])
    assert state["status"] == "succeeded", state.get("worker_error") or state.get("error")
    assert (state["origin_run"], state["initial_checkpoint"]) == (run, cp)
    assert len(exp.history(summary=True)["runs"]) == 2

    e = cli(root, source, "list-evaluations", run, "--limit", "20")["evaluations"][-1]["evaluation_id"]
    decision = cli(root, source, "record-decision", run, e, "compare on another branch",
                   "--aggregate-id", "error_rate", "--followup-run", child["run_id"])
    uses = cli(root, source, "list-uses", run, e, "--aggregate-id", "error_rate", "--limit", "5")
    assert decision["decision_id"] in {use.get("decision_id") for use in uses["uses"]}
    first_page = cli(root, source, "read-results", run, e, "--limit", "1")
    cursor = first_page["next_cursor"]
    assert cursor
    expected = exp.read_results(run, e, limit=3, cursor=cursor)

    backup = root.with_name("restored")
    clone = source.with_name("clone")
    shutil.copytree(root, backup)
    shutil.copytree(source, clone)
    root.rename(root.with_name("offline-store"))
    source.rename(source.with_name("offline-source"))
    moved = Experiment(backup, source=clone)
    assert cli(backup, clone, "read-results", run, e, "--limit", "3", "--cursor", cursor) == expected
    assert moved.delete_checkpoint(cp) == {"checkpoint_id": cp, "result": "deleted"}
    assert cli(backup, clone, "delete-checkpoint", cp)["result"] == "deleted"
    assert moved.verify()["issues"] == []
    assert moved.verify(child["run_id"])["ready"]
    closed = [a for a in moved.history(run)["artifacts"] if a["id"] == cp]
    assert closed[0]["checkpoint_state"] == "deleted"

    # Retrying the successful fork returns its original IDs even after deletion.
    assert moved.start(config="fast.yaml", fork=cp, request_id="fork") == child
    for submit, options in (
        (moved.start, {"branch": branch, "evaluate": cp}),
        (moved.start, {"fork": cp, "config": "fast.yaml"}),
        (moved.resume, {"branch": branch, "checkpoint": cp}),
        (moved.resume, {"branch": branch, "checkpoint": cp, "new_branch": True}),
    ):
        with pytest.raises(ExperimentError) as deleted:
            submit(**options)
        assert deleted.value.code == "invalid_request"
        assert deleted.value.details["checkpoint_id"] == cp
        assert deleted.value.details["checkpoint_state"] == "deleted"
    assert len(moved.history(summary=True)["runs"]) == 2

    # A retained consumer copy must still pass its own checksum after the
    # producer checkpoint is deleted. Damage the backup's copy to test this.
    copied = next(a for a in moved.history(child["run_id"])["artifacts"] if a["kind"] == "input_checkpoint")
    file = next(iter(copied["files"].values()))
    with (backup / file["path"]).open("ab") as stream:
        stream.write(b"corrupt")
    verification = cli(backup, clone, "verify", exit_code=1)
    assert any(issue.get("artifact_id") == copied["id"] for issue in verification["issues"])
    assert not cli(backup, clone, "verify", "--run", child["run_id"], exit_code=1)["ready"]


def test_replayed_prediction_request_uses_accepted_file_contents(workspace):
    root, source = workspace
    exp = Experiment(root, source=source)
    branch = exp.branch()
    (source / "score.yaml").write_text(yaml.safe_dump({"extends": INLINE, "plan": ["evaluate"]}))
    predictions = source / "predictions.json"
    predictions.write_text(json.dumps({"test/0": 0, "test/1": 1, "test/2": 1, "test/3": 0}))
    args = {"branch": branch, "config": "score.yaml", "predictions": predictions, "request_id": "external"}
    run = exp.start(**args)
    predictions.write_text("{}")
    assert exp.start(**args) == run
    state = wait(exp, run)
    assert state["status"] == "succeeded", state.get("worker_error") or state.get("error")
    evaluation = exp.list_evaluations(run, limit=1)["evaluations"][0]["evaluation_id"]
    aggregate = exp.get_aggregate(run, evaluation, "error_rate")
    assert aggregate["value"] == 0
    assert exp.start(**args) == run
    assert len(exp.history(summary=True)["runs"]) == 1


def test_stop_during_final_evaluation_keeps_successful_training(worker_workspace):
    root, source = worker_workspace
    (source / "training.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml",
        "components": {"evaluator": {"implementation": "worker_cases.StopAfterTwoResults"}},
    }))
    exp = Experiment(root, source=source)
    run = exp.start(exp.branch(), "training.yaml")

    def two_test_results():
        for evaluation in exp.list_evaluations(run, limit=3)["evaluations"]:
            if evaluation["conditions"]["split"] == "test":
                return exp.get_evaluation(run, evaluation["evaluation_id"])["result_count"] == 2
        return False

    state = wait(exp, run, until=two_test_results)
    assert state["status"] == "running", state.get("error")
    assert state["stages"] == {"train": "succeeded", "evaluate": "running"}
    last = exp.list_evaluations(run, limit=3)["evaluations"][-1]["evaluation_id"]
    first = exp.read_results(run, last, limit=1)
    assert [r["result_id"] for r in first["results"]] == ["test/0"]
    assert first["evaluation_state"] == "running" and first["next_cursor"]
    assert exp.read_results(run, last, limit=1, after="test/1") == {
        "results": [], "next_cursor": None, "evaluation_state": "running",
    }
    assert cli(root, source, "stop", run) == {"run_id": run, "stop_requested": True}
    outcome = cli(root, source, "wait", run, "--timeout", "60")
    assert outcome["status"] == "interrupted"
    assert outcome["stages"] == {"train": "succeeded", "evaluate": "interrupted"}
    assert any(a["kind"] == "checkpoint" and a["checkpoint_state"] == "retained"
               for a in exp.history(run)["artifacts"])
    stopped = exp.get_evaluation(run, last)
    assert (stopped["state"], stopped["complete"], stopped["result_count"]) == ("interrupted", None, 2)
    continuation = exp.read_results(run, last, limit=3, cursor=first["next_cursor"])
    assert continuation["evaluation_state"] == "running" and continuation["next_cursor"] is None
    assert [r["result_id"] for r in continuation["results"]] == ["test/1"]
    assert exp.read_results(run, last, limit=1, after="test/1") == {
        "results": [], "next_cursor": None, "evaluation_state": "interrupted",
    }


@pytest.mark.parametrize("failed_stage", ["train", "evaluate"])
def test_stop_after_a_parallel_stage_failure_keeps_both_outcomes(worker_workspace, failed_stage):
    root, source = worker_workspace
    if failed_stage == "train":
        trainer = "worker_cases.FailingParallelMiniBatch"
        evaluator = {"implementation": "worker_cases.StopAfterTwoResults"}
        reason = "trainer failed after saving its XOR checkpoint"
        stopped_reason = "XOR evaluation interrupted"
        other = "evaluate"
    else:
        trainer = "worker_cases.ParallelMiniBatch"
        evaluator = {"settings": {"min_count": 5}}
        reason = "test: required 5 evaluated samples, got 4"
        stopped_reason = "trainer stopped after its last round"
        other = "train"
    (source / "parallel.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "components": {
            "trainer": {"implementation": trainer, "settings": {
                "rounds": 1, "save_every": 1, "selection_metric": "error_rate"}},
            "evaluator": evaluator,
        },
    }))
    exp = Experiment(root, source=source)
    run = exp.start(exp.branch(), "parallel.yaml")
    ongoing = {failed_stage: "failed", other: "running"}

    def ready_to_stop():
        if exp.status(run)["stages"] != ongoing:
            return False
        evaluation = exp.list_evaluations(run, limit=2)["evaluations"][-1]
        return exp.get_evaluation(run, evaluation["evaluation_id"])["result_count"] >= 2

    try:
        state = wait(exp, run, until=ready_to_stop)
        assert state["status"] == "running" and state["stages"] == ongoing, state
        assert state["stage_reasons"][failed_stage] == reason
    finally:
        if exp.status(run)["status"] not in TERMINAL:
            exp.stop(run)
    final = wait(exp, run)
    assert final["status"] == "failed" and final["error"]["code"] == "execution_failed", final
    assert final["stages"] == {failed_stage: "failed", other: "interrupted"}
    assert final["stage_reasons"][failed_stage] == state["stage_reasons"][failed_stage]
    assert final["stage_reasons"][other] == stopped_reason
    history = exp.history(run)
    endings = {e["payload"]["stage"]: e["payload"]["reason"] for e in history["events"]
               if e["kind"] == "stage_changed" and e["payload"]["status"] in {"failed", "interrupted"}}
    assert endings == final["stage_reasons"]
    checkpoint, = (a for a in history["artifacts"] if a["kind"] == "checkpoint")
    evaluation = exp.list_evaluations(run, limit=2)["evaluations"][-1]
    assert evaluation["target"]["checkpoint_id"] == checkpoint["id"]
    assert evaluation["state"] == final["stages"]["evaluate"]


def test_sequential_updates_restore_both_named_xor_models(workspace):
    root, source = workspace
    # Two learning rates produce distinct, exactly known states after one pass.
    # Post-training and later independent evaluation must restore both by name.
    (source / "paired.py").write_text("""
import numpy as np
from automl.trainer import Trainer
from examples.xor.components.scoring import Accuracy

class Sequential(Trainer):
    def train(self, components, context, *, start_method):
        version, data = context.open_dataset(components)
        samples = list(data.iter_samples(split="train"))
        x = np.array([sample.data for sample in samples])
        y = np.array([sample.metadata["label"] for sample in samples])
        ids = [sample.sample_id for sample in samples]
        models = {name: context.prepare_model(components, name) for name in ("model", "second")}
        def states():
            return {name: model.state_dict() for name, model in models.items()}
        context.start_training(model_states=states(), training_state={}, progress={"step": 0})
        for step, (name, model) in enumerate(models.items(), start=1):
            model.update(x, y, rate=step)
            context.add(usage_id=name, position=step, dataset_version=version,
                        split="train", sample_ids=ids, details={"model": name})
        checkpoint = context.save_checkpoint(model_states=states(), training_state={},
                                             progress={"step": 2}, usage_range=2)
        return {"checkpoint": checkpoint, "usage_range": 2, "reason": "both_models_updated"}

class ScorePair(Accuracy):
    def evaluate(self, components, context, model, *, predictions=None):
        result = super().evaluate(components, context, model["second"])
        result["weights"] = {name: part.state_dict()["weight"] for name, part in model.items()}
        return result
""")
    (source / "paired.yaml").write_text(yaml.safe_dump({
        "extends": INLINE,
        "components": {
            "trainer": {"implementation": "paired.Sequential"},
            "second": {"implementation": "examples.xor.components.model.ProductLogistic"},
            "evaluator": {"implementation": "paired.ScorePair"},
        },
    }))
    exp = Experiment(root, source=source)
    run = exp.start(exp.branch(), "paired.yaml")
    outcome = wait(exp, run)
    assert outcome["status"] == "succeeded", outcome.get("error")
    history = exp.history(run)
    checkpoint = next(item for item in history["artifacts"] if item["kind"] == "checkpoint")
    assert checkpoint["details"]["model_names"] == ["model", "second"]
    replay = exp.start(exp.branch(), evaluate=checkpoint["id"])
    assert wait(exp, replay)["status"] == "succeeded"
    for measured_run in (run, replay):
        evaluation, = exp.list_evaluations(measured_run, limit=5)["evaluations"]
        result = evaluation["result"]
        assert result["weights"] == {"model": -0.5, "second": -1.0}
        assert result["accuracy"] == 1.0
    assert exp.verify(replay)["ready"]


def test_repeated_evaluation_uses_its_origin_and_checks_current_source(workspace):
    root, source = workspace
    exp = Experiment(root, source=source)
    model_module = source / "versioned.py"
    model = "from examples.xor.components.model import ProductLogistic\nclass Versioned(ProductLogistic):\n"
    model_module.write_text(model + "    pass\n")
    (source / "train.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "plan": ["train"],
        "components": {"model": {"implementation": "versioned.Versioned"}},
    }))
    run = exp.start(exp.branch(), "train.yaml")
    trained = wait(exp, run)
    assert trained["status"] == "succeeded", trained["error"]
    cp = max((a for a in exp.history(run)["artifacts"] if a["kind"] == "checkpoint"),
             key=lambda a: a["order"])["id"]

    model_module.write_text(model + """
    def load_state_dict(self, state):
        raise ValueError("incompatible comparison model")
""")
    (source / "base-evaluation.yaml").write_text(yaml.safe_dump({"components": {"evaluator": {
        "implementation": "examples.xor.components.scoring.Accuracy",
        "settings": {"split": "validation", "min_count": 1},
    }}}))
    (source / "compare.yaml").write_text(yaml.safe_dump({
        "extends": "base-evaluation.yaml", "components": {"evaluator": {"settings": {"min_count": 2}}},
    }))
    comparison = exp.start(exp.branch(), "compare.yaml", evaluate=cp)
    state = wait(exp, comparison)
    assert state["status"] == "succeeded", state["error"]

    def conditions(run_id):
        return next(event["payload"] for event in exp.history(run_id)["events"]
                    if event["kind"] == "evaluation_conditions")

    first = conditions(comparison)
    assert first["origin_run"] == run
    assert first["source"] == first["previous_source"] == trained["source_id"]
    settings = first["changes"]["evaluator"]["settings"]
    assert (settings["split"], settings["min_count"]) == ("validation", 2)
    branch = exp.branch(origin_run=comparison)
    derived = cli(root, source, "start", "--branch", branch, "--evaluate", cp)["run_id"]
    result = wait(exp, derived)
    assert result["status"] == "succeeded", result["error"]
    assert result["config"]["components"]["evaluator"] == first["changes"]["evaluator"]
    inherited = conditions(derived)
    assert (inherited["origin_run"], inherited["changes"], inherited["source"]) == (comparison, {}, first["source"])

    args = ["start", "--branch", branch, "--evaluate", cp, "--current-source"]
    before = exp.history(summary=True)["runs"]
    rejected = cli(root, source, *args, exit_code=1)
    assert rejected["code"] == "invalid_config"
    assert "incompatible comparison model" in rejected["message"]
    assert exp.history(summary=True)["runs"] == before

    model_module.write_text(model + """
    def predict(self, features):
        return 1 - super().predict(features)
""")
    current = cli(root, source, *args)["run_id"]
    result = wait(exp, current)
    assert result["status"] == "succeeded", result["error"]
    live = conditions(current)
    assert live["previous_source"] == first["source"]
    assert live["source"] != first["source"]

    def accuracy(run_id):
        ev = exp.list_evaluations(run_id, limit=1)["evaluations"][0]
        assert ev["conditions"]["settings"] == settings
        return exp.get_aggregate(run_id, ev["evaluation_id"], "accuracy")["value"]

    assert accuracy(comparison) == accuracy(derived)
    assert accuracy(current) == 1 - accuracy(derived)

    # The evaluator's branch can descend from a current-source comparison.
    # An ordinary evaluation still uses the model belonging to the checkpoint.
    original_again = exp.start(exp.branch(origin_run=current), evaluate=cp)
    assert wait(exp, original_again)["status"] == "succeeded"
    target = exp.list_evaluations(original_again, limit=1)["evaluations"][0]["target"]
    assert target["model_source_id"] == trained["source_id"]
    assert accuracy(original_again) == accuracy(derived)

    wrong_model = {"components": {"model": {"implementation": "examples.xor.components.model.TinyMLP"}}}
    (source / "wrong-model.yaml").write_text(yaml.safe_dump(wrong_model))
    with pytest.raises(ExperimentError):
        exp.start(exp.branch(), "wrong-model.yaml", evaluate=cp)
    (root / "runs" / run / "replay.json").unlink()
    for use_current in (False, True):
        with pytest.raises(ExperimentError, match="manifest"):
            exp.start(exp.branch(), evaluate=cp, current_source=use_current)


def test_project_prediction_output_can_be_scored_in_another_run(workspace):
    root, source = workspace
    exp = Experiment(root, source=source)
    (source / "exporter.py").write_text("""
import json
from examples.xor.components.scoring import Accuracy

class ExportPredictions(Accuracy):
    def evaluate(self, components, context, model, *, predictions=None):
        result = super().evaluate(components, context, model, predictions=predictions)
        _, dataset = context.open_dataset(components)
        values = {sample.sample_id: int(model.predict([sample.data])[0])
                  for sample in dataset.iter_samples(split=self.split)}
        context.save_artifact("predictions.json", json.dumps(values).encode())
        return result
""")
    (source / "produce.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "components": {"evaluator": {"implementation": "exporter.ExportPredictions"}},
    }))
    producer = exp.start(exp.branch(), "produce.yaml")
    produced = wait(exp, producer)
    assert produced["status"] == "succeeded", produced["error"]
    output = next(a for a in exp.history(producer)["artifacts"]
                  if a["kind"] == "output" and "predictions.json" in a["files"])
    original = exp.get_aggregate(producer, output["details"]["evaluation_id"], "accuracy")["value"]
    (source / "score.yaml").write_text(yaml.safe_dump({
        "extends": INLINE, "plan": ["evaluate"],
        "components": {"evaluator": {"implementation": "examples.xor.components.scoring.Accuracy"}},
    }))
    scored = cli(root, source, "start", "score.yaml", "--branch", exp.branch(),
                 "--prediction-artifact", output["id"])["run_id"]
    final = wait(exp, scored)
    assert final["status"] == "succeeded", final["error"]
    ev = exp.list_evaluations(scored, limit=1)["evaluations"][0]
    assert ev["target"]["source_run"] == producer
    assert ev["target"]["prediction_artifact"] == output["id"]
    assert exp.get_aggregate(scored, ev["evaluation_id"], "accuracy")["value"] == original
    assert exp.verify(scored)["ready"]


@pytest.mark.parametrize(("minimum", "required", "outcome"), [
    (4, False, "succeeded"), (5, False, "skipped"), (5, True, "failed"),
])
def test_best_checkpoint_only_uses_complete_validation(worker_workspace, minimum, required, outcome):
    root, source = worker_workspace
    trainer = {"settings": {"final_checkpoint": "best"}}
    if required:
        trainer = {"implementation": "worker_cases.RequireBest", "settings": {
            "rounds": 2, "save_every": 1, "final_checkpoint": "best", "selection_metric": "error_rate",
        }}
    (source / "best.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml",
        "components": {
            "trainer": trainer,
            "validation": {"settings": {"min_count": minimum}},
        },
    }))
    exp = Experiment(root, source=source)
    run = exp.start(exp.branch(), "best.yaml")
    state = wait(exp, run)
    assert state["status"] == ("failed" if required else "succeeded"), state
    assert state["stages"] == {"train": "succeeded", "evaluate": outcome}
    evaluations = exp.list_evaluations(run, limit=20)["evaluations"]
    if minimum == 4:
        checkpoints = [a for a in exp.history(run)["artifacts"] if a["kind"] == "checkpoint"]
        # Validation error is tied at zero: pick the first trained checkpoint.
        assert [e["result"]["error_rate"] for e in evaluations] == [0, 0, 0]
        assert evaluations[-1]["target"]["checkpoint_id"] == checkpoints[0]["id"]
    else:
        assert len(evaluations) == 2 and all(e["result"]["provisional"] for e in evaluations)
        reason = "XOR test needs a validated checkpoint" if required else "no complete validation result"
        assert state["stage_reasons"]["evaluate"] == reason
        changes = [e["payload"] for e in exp.history(run)["events"] if e["kind"] == "stage_changed"]
        assert {"stage": "evaluate", "status": outcome, "reason": reason} in changes


@pytest.mark.parametrize("partial_round", [1, 2], ids=["provisional-first", "provisional-last"])
@pytest.mark.parametrize(("metric", "minimize", "provisional", "eligible"), [
    ("accuracy", False, 1.0, 0.75), ("error_rate", True, 0.0, 0.25),
], ids=["maximize-accuracy", "minimize-error"])
def test_best_checkpoint_excludes_a_better_provisional_score(
        worker_workspace, metric, minimize, partial_round, provisional, eligible):
    root, source = worker_workspace
    (source / "mixed.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "components": {
            "trainer": {"settings": {"final_checkpoint": "best", "selection_metric": metric, "minimize": minimize}},
            "validation": {"implementation": "worker_cases.MixedValidation",
                           "settings": {"metric": metric, "partial_round": partial_round}},
        },
    }))
    experiment = Experiment(root, source=source)
    run = experiment.start(experiment.branch(), "mixed.yaml")
    status = wait(experiment, run)
    assert status["stages"] == {"train": "succeeded", "evaluate": "succeeded"}, status
    first, second, final = experiment.list_evaluations(run, limit=3)["evaluations"]
    points = {a["order"]: a for a in experiment.history(run)["artifacts"] if a["kind"] == "checkpoint"}
    for round_number, validation in enumerate((first, second), 1):
        complete = round_number != partial_round
        expected = eligible if complete else provisional
        result = validation["result"]
        assert (result["complete"], result[metric], result["count"]) == (complete, expected, 4 if complete else 3)
        aggregate = experiment.get_aggregate(run, validation["evaluation_id"], metric)
        assert (aggregate["value"], aggregate["provisional"]) == (expected, not complete)
        if complete:
            assert points[round_number]["details"]["score"] == expected
            assert final["target"]["checkpoint_id"] == points[round_number]["id"]
            assert final["target"]["metric"]["evaluation_id"] == validation["evaluation_id"]
        else:
            assert points[round_number]["details"]["score"] is None


def test_evaluation_pin_survives_parent_decisions_label_moves_and_deletion(workspace, monkeypatch):
    from automl.experiment import artifacts

    root, source = workspace
    experiment = Experiment(root, source=source)
    branch = experiment.branch()
    trained = experiment.start(branch, "fast.yaml")
    assert experiment.wait(trained, timeout=60)["status"] == "succeeded"
    checkpoints = [a for a in experiment.history(trained)["artifacts"] if a["kind"] == "checkpoint"]
    checkpoint = checkpoints[-1]["id"]
    label = f"{trained}:for-review"
    experiment.label_checkpoint(trained, "for-review", checkpoint)
    parent_evaluation = experiment.list_evaluations(trained, limit=1)["evaluations"][0]["evaluation_id"]
    copying, resume_copy = Event(), Event()
    copies = []
    original = artifacts._copy_content

    def pause_copy(content, destination):
        if destination.name == "states":
            copies.append(destination)
            copying.set()
            assert resume_copy.wait(30)
        return original(content, destination)

    monkeypatch.setattr(artifacts, "_copy_content", pause_copy)
    with ThreadPoolExecutor(max_workers=1) as pool:
        evaluation = pool.submit(experiment.start, branch, evaluate=label, request_id="read")
        try:
            assert copying.wait(30)
            experiment.record_decision(trained, parent_evaluation, "consider another trial")
            experiment.label_checkpoint(trained, "for-review", checkpoints[0]["id"])
            assert experiment.delete_checkpoint(checkpoint)["result"] == "in_use"
        finally:
            resume_copy.set()
        run = evaluation.result(timeout=60)
    assert experiment.delete_checkpoint(checkpoint)["result"] == "deleted"
    assert len(copies) == 1
    assert experiment.wait(run, timeout=60)["status"] == "succeeded"
    assert experiment.status(run)["initial_checkpoint"] == checkpoint
    assert experiment.start(branch, evaluate=label, request_id="read") == run
    assert experiment.verify(run)["ready"]
    # A legitimate deletion preserves provenance. A sibling in the same
    # training run still cannot be substituted for the deleted source.
    with experiment.store.transaction(write=True) as db:
        experiment.store.update_run(db, run, initial_checkpoint=checkpoints[0]["id"])
    for scope in (None, run):
        report = experiment.verify(scope)
        assert not report["ready"]
        assert any(i.get("item") == "input_checkpoint_artifact" for i in report["issues"])



def test_deletion_wins_before_pin_and_failed_admission_replay_keeps_concrete_input(workspace, monkeypatch):
    from contextlib import contextmanager
    from automl.experiment import api

    root, source = workspace
    experiment = Experiment(root, source=source)
    trained = experiment.start(experiment.branch(), "fast.yaml")
    assert experiment.wait(trained, timeout=60)["status"] == "succeeded"
    first, second = [a["id"] for a in experiment.history(trained)["artifacts"] if a["kind"] == "checkpoint"]
    label = f"{trained}:comparison"
    experiment.label_checkpoint(trained, "comparison", first)
    destination = experiment.branch()
    prepare_run = api.prepare_run

    @contextmanager
    def delete_after_selection(store):
        # Selection's read transaction has ended, and no lease exists yet.
        assert experiment.delete_checkpoint(first)["result"] == "deleted"
        experiment.label_checkpoint(trained, "comparison", second)
        with prepare_run(store) as prepared:
            yield prepared

    with monkeypatch.context() as patch:
        patch.setattr(api, "prepare_run", delete_after_selection)
        with pytest.raises(ExperimentError, match="unavailable") as missing:
            experiment.start(destination, evaluate=label, request_id="comparison")
    assert missing.value.details["checkpoint_id"] == first
    assert [r["id"] for r in experiment.history(summary=True)["runs"]] == [trained]

    def launch_failed(*args, **kwargs):
        raise OSError("test launch failed after acceptance")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "launch", launch_failed)
        run = experiment.start(destination, evaluate=label, request_id="comparison")
    assert experiment.status(run)["status"] == "failed"
    assert experiment.status(run)["initial_checkpoint"] == second
    assert experiment.delete_checkpoint(second)["result"] == "deleted"
    assert experiment.start(destination, evaluate=label, request_id="comparison") == run


def test_launch_failure_releases_branch_before_training(workspace, monkeypatch):
    root, source = workspace
    experiment = Experiment(root, source=source)
    branch = experiment.branch()

    def unavailable(*args, **kwargs):
        raise OSError("launch unavailable")

    with monkeypatch.context() as ctx:
        ctx.setattr(engine, "launch", unavailable)
        run = experiment.start(branch, "fast.yaml", request_id="first")
    failed = experiment.status(run)
    assert failed["error"]["code"] == "launch_failed"
    assert failed["stages"] == {"train": "failed", "evaluate": "skipped"}
    assert experiment.start(branch, "fast.yaml", request_id="first") == run
    retried = experiment.start(branch, "fast.yaml", request_id="next")
    assert experiment.wait(retried, timeout=60)["status"] == "succeeded"


def test_dataset_version_after_pretraining_failure(workspace):
    root, source = workspace
    (source / "fail.py").write_text("""
from examples.xor.components.learning import FullBatch
class Fail(FullBatch):
    def train(self, components, context, *, start_method):
        context.open_dataset(components)
        raise ValueError("failed after opening data")
""")
    path = source / "retry.yaml"
    path.write_text(yaml.safe_dump({"extends": INLINE, "components": {
        "trainer": {"implementation": "fail.Fail", "settings": {"selection_metric": "error_rate"}}}}))
    exp = Experiment(root, source=source)
    branch = exp.branch()
    failed = exp.start(branch, path, request_id="first")
    first = exp.wait(failed, timeout=60)
    assert first["status"] == "failed" and not first["training_started"]
    path.write_text(yaml.safe_dump({"extends": "fast.yaml", "components": {"dataset": {"settings": {
        "splits": {"train": [[0, 0, 1], [1, 1, 0]]}}}}}))
    assert exp.start(branch, path, request_id="first") == failed
    new = exp.start(branch, path, request_id="second")
    final = exp.wait(new, timeout=60)
    assert final["status"] == "succeeded", final["stage_reasons"]
    assert final["dataset_versions"]["dataset"] != first["dataset_versions"]["dataset"]
    assert exp.status(failed)["dataset_versions"] == first["dataset_versions"]
    catalog = root / "datasets/xor/inline.sqlite3"
    catalog.rename(catalog.with_suffix(".offline"))
    with pytest.raises(ExperimentError, match="Cannot reproduce") as missing:
        exp.resume(branch)
    assert any(issue["item"] == "dataset_version" for issue in missing.value.details["issues"])
    assert not catalog.exists()
    catalog.with_suffix(".offline").rename(catalog)
    point, = (a for a in exp.history(new)["artifacts"] if a["kind"] == "checkpoint" and a["order"] == 1)
    assert point["details"]["dataset_versions"] == final["dataset_versions"]
    with exp.store.transaction(write=True) as db:
        db.execute("UPDATE artifacts SET details=json_remove(details,'$.dataset_versions') WHERE id=?", (point["id"],))
    for run in (new, None):
        issues = exp.verify(run)["issues"]
        assert any(issue.get("artifact_id") == point["id"] and "dataset bindings" in issue["reason"] for issue in issues)
    with pytest.raises(ExperimentError, match="dataset bindings"):
        exp.resume(branch, checkpoint=point["id"], new_branch=True)
    assert [r["id"] for r in exp.history(summary=True)["runs"]] == [failed, new]
    assert exp.history(failed)["usage"]["committed_samples"] == 0
    assert exp.start(branch, path, request_id="second") == new


def test_failed_resume_recovers_start_only_before_first_commit(workspace):
    root, source = workspace
    (source / "recover.py").write_text("""
from examples.xor.components.learning import FullBatch
class Recover(FullBatch):
    def train(self, components, context, *, start_method):
        if start_method == "resume" and (components.root / "fail").exists():
            start = context.start_training
            def fail(*args, **kwargs):
                start(*args, **kwargs)
                raise ValueError("failed after restoring")
            context.start_training = fail
        return super().train(components, context, start_method=start_method)
""")
    (source / "recover.yaml").write_text(yaml.safe_dump({"extends": "fast.yaml", "components": {
        "trainer": {"implementation": "recover.Recover", "settings": {"rounds": 2, "save_every": 1, "selection_metric": "error_rate"}}}}))
    exp = Experiment(root, source=source)
    branch = exp.branch()
    first = exp.start(branch, "recover.yaml")
    assert exp.wait(first, timeout=60)["status"] == "succeeded"
    (source / "fail").touch()
    failed = exp.resume(branch)
    assert exp.wait(failed, timeout=60)["status"] == "failed"
    (source / "fail").unlink()
    h = exp.history(failed)
    start, = [a for a in h["artifacts"] if a["kind"] == "start_state"]
    assert not h["usage"]["commits"] and h["usage"]["committed_samples"] == 0
    assert exp.training_usage(first, checkpoint=exp.status(failed)["resume_checkpoint"])["committed_samples"] > 0
    assert exp.delete_checkpoint(exp.status(failed)["resume_checkpoint"])["result"] == "deleted"
    payload = root / start["files"]["states"]["path"]
    original = payload.read_bytes()
    payload.write_bytes(b"broken")
    with pytest.raises(ExperimentError):
        exp.resume(branch)
    payload.write_bytes(original)
    recovered = exp.resume(branch)
    status = exp.wait(recovered, timeout=60)
    assert status["status"] == "succeeded", status
    assert status["resume_from"] == failed and status["resume_checkpoint"] == start["id"]
    assert exp.verify(recovered)["ready"]
    points = [a["id"] for a in exp.history(recovered)["artifacts"] if a["kind"] == "checkpoint"]
    assert points
    for point in points:
        exp.delete_checkpoint(point)
    with pytest.raises(ExperimentError, match="No usable checkpoint"):
        exp.resume(branch)


def test_resume_checks_ledger_and_accepted_config_without_rewriting_history(workspace, monkeypatch, caplog):
    from automl.experiment import replay

    root, source = workspace
    exp = Experiment(root, source=source)
    branch = exp.branch()
    run = exp.start(branch, "fast.yaml")
    original = exp.wait(run, timeout=60)
    assert original["status"] == "succeeded"
    points = sorted([a for a in exp.history(run)["artifacts"] if a["kind"] == "checkpoint"], key=lambda a: a["order"])
    latest = points[-1]["id"]
    with exp.store.transaction(write=True) as db:
        db.execute("DELETE FROM dataset_usage_commits WHERE checkpoint_id=?", (latest,))
        exp.store.update_run(db, run, config={**original["config"], "plan": ["train"]})
    assert any(i["item"] == "config_sha256" for i in exp.verify(run)["issues"])
    with pytest.raises(ExperimentError, match="config"):
        exp.resume(branch)
    with exp.store.transaction(write=True) as db:
        exp.store.update_run(db, run, config=original["config"])
    with pytest.raises(ExperimentError, match="usage commit"):
        exp.start(exp.branch(), evaluate=latest)
    with pytest.raises(ExperimentError, match="usage commit"):
        exp.resume(branch, checkpoint=latest)
    probe = replay._probe_environment
    def dependency_change(_root, _tree, _config, recorded):
        return [{"item": "numpy", "dependency": "numpy", "recorded": recorded["numpy"],
                 "current": "different", "severity": "warning", "reason": "Dependency environment differs"}]

    monkeypatch.setattr(replay, "_probe_environment", dependency_change)
    revision = exp.tracking_revisions()
    report = exp.verify(run)
    assert report["warnings"][0]["item"] == "numpy" and not report["ready"]
    assert exp.tracking_revisions() == revision
    resumed = exp.resume(branch)
    state = exp.wait(resumed, timeout=60)
    assert state["status"] == "succeeded", state
    assert state["resume_checkpoint"] == points[-2]["id"]
    events = exp.history(resumed)["events"]
    assert any(e["kind"] == "recovery_selected" and e["payload"]["excluded"][0]["checkpoint_id"] == latest for e in events)
    assert any(e["kind"] == "dependency_warning" and e["payload"]["current"] == "different" for e in events)
    assert "dependency change" in caplog.text
    assert state["execution_environment"] == original["execution_environment"]
    monkeypatch.setattr(replay, "_probe_environment", probe)
    report = exp.verify(resumed)
    assert report["ready"] and not report["warnings"]
    monkeypatch.setattr(replay, "_probe_environment", lambda *_: [
        {"item": "numpy", "dependency": "numpy", "component": "runtime", "current": None,
         "reason": "Required dependency is missing"},
    ])
    assert any(i["item"] == "numpy" for i in exp.verify(resumed)["issues"])


@pytest.mark.parametrize("after_commit", [False, True])
def test_killed_submitter_and_receipt_retry(workspace, after_commit):
    root, source = workspace
    exp = Experiment(root, source=source)
    branch = exp.branch()
    script = """
import os, sys
from automl.experiment import Experiment, engine
from automl.experiment.store import Store
exp = Experiment(sys.argv[1], source=sys.argv[2])
def interrupt(*args, **kwargs):
    os._exit(65)
if sys.argv[4] == "after":
    engine.launch = interrupt
else:
    Store.receipt = interrupt
exp.start(sys.argv[3], "fast.yaml", request_id="killed")
"""
    proc = subprocess.run([sys.executable, "-c", script, str(root), str(source), branch,
                           "after" if after_commit else "before"])
    assert proc.returncode == 65
    runs = exp.history(summary=True)["runs"]
    if after_commit:
        run, = runs
        assert exp.start(branch, "fast.yaml", request_id="killed") == run["id"]
        state = exp.status(run["id"], reconcile=True)
        assert state["error"]["code"] == "launch_failed"
        assert exp.verify(run["id"])["ready"]
    else:
        assert not runs
        run = exp.start(branch, "fast.yaml", request_id="killed")
        assert exp.wait(run, timeout=60)["status"] == "succeeded"
        assert [d.name for d in (root / "runs").iterdir()] == [run]


def test_uncertain_admission_commit_preserves_accepted_materials(workspace, monkeypatch):
    from automl.experiment.store import _Connection

    root, source = workspace
    exp = Experiment(root, source=source)
    branch = exp.branch()
    commit = _Connection.commit
    def lost_reply(db):
        accepted = db.execute("SELECT result FROM requests WHERE request_id='ambiguous'").fetchone()
        commit(db)
        if accepted and not getattr(lost_reply, "injected", False):
            lost_reply.injected = True
            raise OSError("connection lost after commit")
    with monkeypatch.context() as patch:
        patch.setattr(_Connection, "commit", lost_reply)
        accepted = exp.start(branch, "fast.yaml", request_id="ambiguous")
    run = exp.start(branch, "fast.yaml", request_id="ambiguous")
    assert run == accepted and wait(exp, run)["status"] == "succeeded"
    assert exp.verify(run)["ready"] and len(exp.history(summary=True)["runs"]) == 1

def test_recovery_skips_invalid_states_and_refuses_unavailable_dependencies(workspace, monkeypatch):
    import hashlib
    from automl.experiment.state import decode_states, encode_states

    root, source = workspace
    exp = Experiment(root, source=source)
    branch = exp.branch()
    (source / "restore_check.py").write_text("""
import os
from examples.xor.components.learning import FullBatch
class Checked(FullBatch):
    def validate_resume(self, state, progress):
        if progress["rounds"] == 2 and os.getenv("AUTOML_TEST_NO_LOADER"):
            raise ModuleNotFoundError("missing project restore dependency")
        super().validate_resume(state, progress)
""")
    (source / "check.yaml").write_text(yaml.safe_dump({"extends": "fast.yaml", "components": {
        "trainer": {"implementation": "restore_check.Checked", "settings": {
            "rounds": 2, "save_every": 1, "selection_metric": "error_rate"}}}}))
    run = exp.start(branch, "check.yaml")
    assert wait(exp, run)["status"] == "succeeded"
    points = sorted((a for a in exp.history(run)["artifacts"] if a["kind"] == "checkpoint"),
                    key=lambda a: a["order"])
    with monkeypatch.context() as patch:
        patch.setenv("AUTOML_TEST_NO_LOADER", "1")
        with pytest.raises(ExperimentError, match="missing project restore dependency"):
            exp.resume(branch)
        assert [r["id"] for r in exp.history(summary=True)["runs"]] == [run]
    point = points[-1]
    files = point["files"]
    file = root / files["states"]["path"]
    state = decode_states(file.read_bytes())
    invalid = encode_states(state["models"], {**state["training"], "rounds": -1}, state["progress"])
    file.write_bytes(invalid)
    files["states"].update(sha256=hashlib.sha256(invalid).hexdigest(), size=len(invalid))
    with exp.store.transaction(write=True) as db:
        db.execute("UPDATE artifacts SET files=? WHERE id=?", (json.dumps(files), point["id"]))
    with pytest.raises(ExperimentError, match="cannot resume trainer"):
        exp.resume(branch, checkpoint=point["id"])
    assert not exp.verify(run)["ready"]
    resumed = exp.resume(branch)
    assert wait(exp, resumed)["status"] == "succeeded"
    selected, = (e["payload"] for e in exp.history(resumed)["events"] if e["kind"] == "recovery_selected")
    assert selected["selected"] == points[-2]["id"] and selected["excluded"][0]["checkpoint_id"] == point["id"]
    with exp.store.transaction(write=True) as db:
        db.execute("DELETE FROM dataset_usage_commits WHERE checkpoint_id=?", (points[-2]["id"],))
    with pytest.raises(ExperimentError, match="usage commit"):
        exp.resume(branch)
