import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from automl.experiment import Error, source
from automl.experiment.database import Database
from automl.experiment.lifecycle import launch_workspace

from .support import component, evaluator, inputs, process_is_live, rejected, training


_CAPTURE_GATE = """
import sys
import time
from pathlib import Path
from automl.experiment import lifecycle, writer

control = Path(sys.argv[1])
capture = lifecycle.captured_logs

def gated_capture(directory_fd):
    (control / "capture.entered").touch()
    deadline = time.monotonic() + 20
    while not (control / "capture.release").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Capture gate did not open")
        time.sleep(.02)
    return capture(directory_fd)

lifecycle.captured_logs = writer.captured_logs = gated_capture
"""


_MANAGER_COMMIT_FAILURE = """
import os
import signal
import sys
import time
from pathlib import Path
from automl.experiment import writer
from automl.experiment.manager import UnavailableError

mode, stamp = sys.argv[1:3]
stamp = Path(stamp)

def disconnect_on_commit(conn):
    if stamp.exists():
        return
    commit = conn.commit

    def lose_reply():
        if mode == "commit":
            commit()
        os.kill(conn.manager_pid, signal.SIGKILL)
        status = Path(f"/proc/{conn.manager_pid}/stat")
        deadline = time.monotonic() + 10
        while True:
            try:
                state = status.read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state in {"Z", "X"}:
                break
            assert time.monotonic() < deadline, "The manager did not exit"
            time.sleep(.01)
        stamp.write_text(str(conn.manager_pid))
        raise UnavailableError("The commit reply was lost")

    conn.commit = lose_reply
"""


def _capture_entered(workspace):
    deadline = time.monotonic() + 15
    while not (workspace.control / "capture.entered").exists():
        assert time.monotonic() < deadline, "The process did not reach capture preparation"
        time.sleep(.02)


def _cli(workspace, *args):
    return [sys.executable, "-m", "automl", "--store", str(workspace.directory), *map(str, args)]


def _wait_for_captured_logs(child, logs):
    directory = Path(child["cwd"]).parent
    deadline = time.monotonic() + 10
    while any(not (directory / name).exists() or (directory / name).read_bytes() != content
              for name, content in logs.items()):
        assert time.monotonic() < deadline, "The writer did not capture the logs"
        time.sleep(.02)


def _instrument_writer(monkeypatch, script, *arguments):
    process_command = source.process_command

    def instrumented(module, *args):
        command = process_command(module, *args)
        if module == "automl.experiment.writer":
            invoke = """
from automl.experiment import writer
store, run_id, launch_id, ready_fd = sys.argv[-4:]
writer.main(store, int(run_id), launch_id, int(ready_fd))
"""
            return [*command[:4], "-c", script + invoke, *map(str, arguments), *map(str, args)]
        return command

    monkeypatch.setattr(source, "process_command", instrumented)


def test_stop_commits_while_writer_prepares_terminal_logs(workspace, monkeypatch):
    _instrument_writer(monkeypatch, _CAPTURE_GATE, workspace.control)
    run = workspace.start(request_id="launch")
    try:
        _capture_entered(workspace)
        before = workspace.reader.status(run_id=run).payload
        assert before["state"] == "running"
        assert before["stages"] == [{"kind": "train", "state": "succeeded"}]
        assert workspace.reader.read(record="logs", run_id=run).payload == {"logs": []}

        stopped = subprocess.run(
            _cli(workspace, "stop", "--request-id", "stop-before-terminal", "--run-id", run),
            capture_output=True, text=True, timeout=10, check=True,
        )
        assert json.loads(stopped.stdout) == {"run_id": run}
    finally:
        workspace.release("capture")

    final = workspace.wait(run, state="interrupted")
    assert final["stop_request_id"] == "stop-before-terminal"
    assert final["stages"] == before["stages"]
    assert workspace.log(run, "stdout") == b"training checkpoint recorded\n"
    assert workspace.log(run, "stderr") == b"trainer diagnostic\n"


def test_recovery_rechecks_receipt_and_preserves_protection_during_log_preparation(workspace):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    run = workspace.start(
        components=training({"gate": "train"}), link_kind="continuation",
        origin_run_id=origin, link_checkpoint_id=checkpoint,
    )
    child = workspace.entered("train", run_id=run)
    _wait_for_captured_logs(child, {"stdout": b"training checkpoint recorded\n", "stderr": b"trainer diagnostic\n"})
    os.kill(child["ppid"], signal.SIGKILL)
    deadline = time.monotonic() + 10
    while any(process_is_live(child[key]) for key in ("pid", "ppid")):
        assert time.monotonic() < deadline, "The writer or its child survived"
        time.sleep(.02)

    arguments = ["--store", str(workspace.directory), "status", "--request-id", "competing", "--run-id", str(run)]
    invoke = """
from automl.cli import main
sys.exit(main(sys.argv[2:]))
"""
    command = [sys.executable, "-c", _CAPTURE_GATE + invoke, str(workspace.control), *arguments]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            _capture_entered(workspace)
            winner = subprocess.run(
                _cli(workspace, "status", "--request-id", "competing", "--run-id", origin),
                capture_output=True, text=True, timeout=10, check=True,
            )
            assert json.loads(winner.stdout)["state"] == "succeeded"
            blocked = subprocess.run(
                _cli(workspace, "delete-checkpoint-state", "--request-id", "remove", "--checkpoint-id", checkpoint),
                capture_output=True, text=True, timeout=10,
            )
            assert blocked.returncode == 1
            assert json.loads(blocked.stderr)["code"] == "invalid_request"
            assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint).payload["state_digest"]
            assert workspace.reader.status(run_id=run).payload["state"] == "running"
        finally:
            workspace.release("capture")
        output, error = process.communicate(timeout=15)
    assert process.returncode == 1, (output, error)
    assert json.loads(error)["code"] == "request_conflict"
    assert workspace.reader.status(run_id=run).payload["state"] == "running"

    assert workspace.store.status(run_id=run, request_id="reconcile").payload["state"] == "interrupted"
    assert workspace.log(run, "stdout") == b"training checkpoint recorded\n"
    assert workspace.log(run, "stderr") == b"trainer diagnostic\n"
    assert workspace.store.delete_checkpoint_state(
        checkpoint_id=checkpoint, request_id="remove",
    ).payload == {"checkpoint_id": checkpoint}


def test_finalization_reuses_retained_logs_when_staging_is_unavailable(workspace, monkeypatch):
    origin = workspace.start()
    workspace.wait(origin)
    logs = {name: workspace.log(origin, name) for name in ("stdout", "stderr")}
    script = """
import errno
import sys
from automl.experiment.database import Database

prepare = Database.prepare_blob
retained = {bytes.fromhex(data) for data in sys.argv[1:-4]}

def fail_preparation(database, content, **kwargs):
    if content in retained:
        raise OSError(errno.ENOSPC, "injected staging failure for a retained log")
    return prepare(database, content, **kwargs)

Database.prepare_blob = fail_preparation
"""
    _instrument_writer(monkeypatch, script, *(content.hex() for content in logs.values()))
    normal = workspace.start()
    workspace.wait(normal)
    assert {name: workspace.log(normal, name) for name in logs} == logs

    lost = workspace.start(components=training({"gate": "train"}))
    child = workspace.entered("train", run_id=lost)
    _wait_for_captured_logs(child, logs)
    os.kill(child["ppid"], signal.SIGKILL)
    deadline = time.monotonic() + 10
    while any(process_is_live(child[key]) for key in ("pid", "ppid")):
        assert time.monotonic() < deadline, "The writer or its child survived"
        time.sleep(.02)

    def fail_preparation(database, content, **kwargs):
        raise OSError("injected staging failure during recovery")

    monkeypatch.setattr(Database, "prepare_blob", fail_preparation)
    assert workspace.store.status(run_id=lost, request_id="reconcile").payload["state"] == "interrupted"
    assert {name: workspace.log(lost, name) for name in logs} == logs


def test_writer_recovers_an_unrelated_aborted_store_write(workspace):
    run_id = workspace.start(components=training({"gate": "during-manager-loss"}))
    child = workspace.entered("during-manager-loss", run_id=run_id)
    database = Database(workspace.directory)
    with database.transaction() as conn:
        previous_manager = conn.manager_pid

    # Exit the owner while a request awaits commit from a different process.
    subprocess.run(
        [sys.executable, "-c", """
import os
import signal
import sys
from automl.experiment.database import Database

with Database(sys.argv[1]).transaction(write=True) as conn:
    assert conn.manager_pid == int(sys.argv[2])
    conn.execute(
        "INSERT INTO requests (request_id, operation, arguments, result) "
        "VALUES ('aborted-write', 'judge', '{}', '{}')",
    )
    os.kill(conn.manager_pid, signal.SIGKILL)
    os._exit(0)
""", str(workspace.directory), str(previous_manager)],
        check=True, timeout=20,
    )

    deadline = time.monotonic() + 15
    while process_is_live(previous_manager):
        assert time.monotonic() < deadline, "The old manager did not exit"
        time.sleep(.02)
    with database.transaction() as conn:
        assert conn.manager_pid != previous_manager
        assert conn.execute(
            "SELECT request_id FROM requests WHERE request_id='aborted-write'",
        ).fetchone() is None
    assert process_is_live(child["pid"])
    assert process_is_live(child["ppid"])
    assert workspace.reader.status(run_id=run_id).payload["state"] == "running"
    workspace.release("during-manager-loss")
    workspace.wait(run_id)

    checkpoint = workspace.reader.read(record="checkpoint", checkpoint_id=workspace.checkpoint(run_id))
    assert checkpoint.blobs[checkpoint.payload["state_digest"]] == b"checkpoint state"
    assert workspace.store.judge(request_id="aborted-write", body="Retried after rollback").payload == {
        "judgment_id": 1,
    }


@pytest.mark.parametrize("after_commit", [False, True], ids=["before-commit", "after-commit"])
def test_checkpoint_reply_is_recovered_after_manager_loss(workspace, monkeypatch, after_commit):
    script = _MANAGER_COMMIT_FAILURE + """
record = writer._APPEND["record_checkpoint"]

def checkpoint(database, conn, run_id, **arguments):
    result = record(database, conn, run_id, **arguments)
    disconnect_on_commit(conn)
    return result

writer._APPEND["record_checkpoint"] = checkpoint
"""
    stamp = workspace.control / "manager-killed"
    _instrument_writer(monkeypatch, script, "commit" if after_commit else "rollback", stamp)
    run_id = workspace.start(components=training({"replay_checkpoint": True}))
    workspace.wait(run_id)
    assert stamp.is_file()
    with Database(workspace.directory).transaction() as conn:
        assert conn.manager_pid != int(stamp.read_text())

    points = workspace.reader.read(record="checkpoints", run_id=run_id).payload["checkpoints"]
    [point] = points
    checkpoint_id = point["checkpoint_id"]
    result = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    assert result.blobs[result.payload["state_digest"]] == b"checkpoint state"
    assert result.payload["checkpoint_extents"] == [
        {"checkpoint_id": checkpoint_id, "process": 0, "end_position": 1},
        {"checkpoint_id": checkpoint_id, "process": 2, "end_position": 1},
    ]
    uses = workspace.reader.read(record="usages", run_id=run_id).payload["usages"]
    assert [(item["process"], item["position"]) for item in uses] == [(2, 1), (0, 1), (0, 2)]


def test_manager_loss_after_spawn_does_not_spawn_a_second_child(workspace, monkeypatch):
    script = _MANAGER_COMMIT_FAILURE + """
from subprocess import Popen

read = writer._AcceptedLaunch.read
spawns = stamp.with_suffix(".spawns")

def at_spawn(launch, conn):
    run = read(launch, conn)
    if conn.writable and run is not None and run["state"] == "accepted":
        disconnect_on_commit(conn)
    return run

def track_child(command, **kwargs):
    process = Popen(command, **kwargs)
    if "automl.experiment.child" in command:
        with spawns.open("a") as stream:
            stream.write(str(process.pid) + "\\n")
    return process

writer._AcceptedLaunch.read = at_spawn
writer.subprocess.Popen = track_child
"""
    stamp = workspace.control / "manager-killed"
    _instrument_writer(monkeypatch, script, "commit", stamp)
    run_id = workspace.start()
    workspace.wait(run_id)
    assert stamp.is_file()
    assert len(stamp.with_suffix(".spawns").read_text().splitlines()) == 1


def test_terminal_commit_retries_with_the_supervisor_still_live(workspace, monkeypatch):
    script = _MANAGER_COMMIT_FAILURE + """
from automl.experiment import lifecycle

finalize = writer.finalize

def finish(database, conn, run_id, launch_id, **arguments):
    result = finalize(database, conn, run_id, launch_id, **arguments)
    if result is not None:
        disconnect_on_commit(conn)
        commit = conn.commit

        def guarded_commit():
            assert lifecycle.writer_observation(database.root, run_id, launch_id)["state"] == "locked"
            commit()
            (stamp.parent / "terminal.entered").touch()
            deadline = time.monotonic() + 15
            while not (stamp.parent / "terminal.release").exists():
                assert time.monotonic() < deadline, "The terminal cleanup gate did not open"
                time.sleep(.01)

        conn.commit = guarded_commit
    return result

writer.finalize = finish
"""
    stamp = workspace.control / "manager-killed"
    _instrument_writer(monkeypatch, script, "rollback", stamp)
    run_id = workspace.start()
    try:
        assert workspace.reader.wait(run_id=run_id, timeout=15).payload["state"] == "succeeded"
        deadline = time.monotonic() + 10
        while not (workspace.control / "terminal.entered").exists():
            assert time.monotonic() < deadline, "The supervisor did not commit terminal state"
            time.sleep(.01)
        assert stamp.is_file()
        target = workspace.reader.read(record="run_control", run_id=run_id).payload["target"]
        shutil.rmtree(launch_workspace(workspace.directory, run_id, target["launch_id"]))
    finally:
        workspace.release("terminal")
    assert workspace.log(run_id, "stdout") == b"training checkpoint recorded\n"
    assert workspace.log(run_id, "stderr") == b"trainer diagnostic\n"


def test_lost_evaluator_start_reply_keeps_one_unconfirmed_call(workspace, monkeypatch):
    script = _MANAGER_COMMIT_FAILURE + """
record = writer._MEASUREMENT["start_evaluation_call"]

def start_call(conn, run_id, **arguments):
    result = record(conn, run_id, **arguments)
    disconnect_on_commit(conn)
    return result

writer._MEASUREMENT["start_evaluation_call"] = start_call
"""
    stamp = workspace.control / "manager-killed"
    _instrument_writer(monkeypatch, script, "commit", stamp)
    run_id = workspace.start(components=training({"verify": True}))
    workspace.wait(run_id, state="failed")
    assert stamp.is_file()
    [call] = workspace.reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"]
    assert call["outcome"] == "unconfirmed"
    assert call["component_name"] == "trainer"


def test_writer_and_child_outlive_the_accepting_process(workspace):
    start_script = """
import json
import sys
from automl.experiment import Store

result = Store(sys.argv[1]).start(project_root=sys.argv[2], request_id="detached",
                                 **json.loads(sys.argv[3]))
print(json.dumps(result.payload))
"""
    args = workspace.start_args(components=training({"gate": "child"}))
    command = [sys.executable, "-c", start_script, str(workspace.directory), str(workspace.project), json.dumps(args)]
    accepted = subprocess.run(command, cwd=workspace.project, capture_output=True, text=True,
                              check=True, timeout=20)
    run_id = json.loads(accepted.stdout)["run_id"]
    before = workspace.entered("child", run_id=run_id)
    assert process_is_live(before["pid"])
    assert process_is_live(before["ppid"])
    workspace.release("child")
    workspace.wait(run_id)
    assert workspace.log(run_id, "stdout") == b"training checkpoint recorded\n"


@pytest.mark.parametrize("cooperative", [True, False], ids=["cooperative", "forced"])
def test_stop_finishes_the_child_and_retains_committed_facts(workspace, cooperative):
    run_id = workspace.start(
        plan="train_then_evaluate",
        components=training({"gate": "train", "cooperative": cooperative, "verify": True},
                            evaluator("measure", measure=True)),
    )
    child = workspace.entered("train", run_id=run_id)
    for request in ("stop-first", "stop-again", "stop-first"):
        assert workspace.store.stop(request_id=request, run_id=run_id).payload == {"run_id": run_id}
    status = workspace.wait(run_id, state="interrupted")
    assert status["stop_request_id"] == "stop-first"
    assert [(row["kind"], row["state"]) for row in status["stages"]] == [
        ("train", "interrupted"), ("evaluate", "skipped"),
    ]
    assert not process_is_live(child["pid"])
    assert len(workspace.reader.read(record="usages", run_id=run_id).payload["usages"]) == 3
    assert len(workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]) == 1
    assert workspace.checkpoint(run_id) > 0
    names = {item["name"] for item in workspace.reader.read(record="logs", run_id=run_id).payload["logs"]}
    assert "stdout" in names and "stderr" in names
    if cooperative:
        assert workspace.log(run_id, "after_stop") == b"flushed before interruption"
    else:
        assert "after_stop" not in names


def test_stop_during_construction_skips_pending_stages(workspace):
    run_id = workspace.start(
        plan="train_then_evaluate",
        components=training({"construct_gate": "generating"}, evaluator("measure", measure=True)),
    )
    child = workspace.entered("generating", run_id=run_id)
    assert workspace.reader.status(run_id=run_id).payload["stages"] == [
        {"kind": "train", "state": "pending"}, {"kind": "evaluate", "state": "pending"},
    ]
    workspace.store.stop(request_id="stop", run_id=run_id)
    status = workspace.wait(run_id, state="interrupted")
    assert status["stages"] == [
        {"kind": "train", "state": "skipped"}, {"kind": "evaluate", "state": "skipped"},
    ]
    assert not process_is_live(child["pid"])
    assert workspace.reader.read(record="checkpoints", run_id=run_id).payload == {"checkpoints": []}


def test_stop_during_evaluation_keeps_successful_training_and_partial_evaluation(workspace):
    components = training(
        {"select": ["measure", "hold"]},
        evaluator("hold", gate="evaluation", cooperative=True),
        evaluator("measure", measure=True),
    )
    run_id = workspace.start(plan="train_then_evaluate", components=components)
    child = workspace.entered("evaluation", run_id=run_id)
    workspace.store.stop(request_id="stop", run_id=run_id)
    status = workspace.wait(run_id, state="interrupted")
    assert [(row["kind"], row["state"]) for row in status["stages"]] == [
        ("train", "succeeded"), ("evaluate", "interrupted"),
    ]
    assert not process_is_live(child["pid"])
    checkpoint_id = workspace.checkpoint(run_id)
    before_stop, = workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    assert before_stop["input_checkpoint_id"] == checkpoint_id
    result = workspace.reader.read(record="evaluation", evaluation_id=before_stop["evaluation_id"])
    assert len(result.payload["measurements"]) == 1
    assert [row["name"] for row in result.payload["evaluation_blobs"]] == ["echo/measure"]
    assert workspace.log(run_id, "after_stop") == b"flushed before interruption"


def test_stop_order_is_decided_before_normal_child_exit(workspace):
    run_id = workspace.start(components=training({"exit_gate": "exit"}))
    workspace.entered("exit", run_id=run_id)
    before = workspace.reader.status(run_id=run_id).payload
    assert before["state"] == "running"
    assert before["stages"] == [{"kind": "train", "state": "succeeded"}]
    workspace.store.stop(request_id="stop-before-exit", run_id=run_id)
    workspace.release("exit")
    after = workspace.wait(run_id, state="interrupted")
    assert after["stop_request_id"] == "stop-before-exit"
    assert after["stages"] == before["stages"]

    completed = workspace.start()
    final = workspace.wait(completed)
    assert workspace.store.stop(request_id="stop-after-exit", run_id=completed).payload == {"run_id": completed}
    assert workspace.reader.status(run_id=completed).payload == {
        key: value for key, value in final.items() if key not in {"observed_at", "deadline_reached"}
    }
    assert final["stop_request_id"] is None


@pytest.mark.parametrize("operation", ["status", "wait"])
def test_loss_of_writer_interrupts_only_on_writable_observation(workspace, operation):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    continuation = {
        "origin_run_id": origin,
        "link_kind": "continuation",
        "link_checkpoint_id": checkpoint,
    }
    run_id = workspace.start(components=training({"gate": "train", "verify": True}), **continuation)
    child = workspace.entered("train", run_id=run_id)
    assert child["ppid"] != os.getpid()
    assert process_is_live(child["pid"]) and process_is_live(child["ppid"])
    os.kill(child["ppid"], signal.SIGKILL)
    deadline = time.monotonic() + 10
    while any(process_is_live(child[key]) for key in ("pid", "ppid")) and time.monotonic() < deadline:
        time.sleep(.015)
    assert not process_is_live(child["pid"]), "Child outlived the writer"

    recorded = workspace.reader.wait(run_id=run_id, timeout=0).payload
    assert recorded["state"] == "running"
    assert recorded["finished_at"] is None
    if operation == "wait":
        reconciled = workspace.store.wait(request_id="reconcile", run_id=run_id, timeout=10).payload
        assert reconciled.pop("deadline_reached") is False
        assert reconciled.pop("observed_at") is not None
    else:
        reconciled = workspace.store.status(request_id="reconcile", run_id=run_id).payload
    assert reconciled["state"] == "interrupted"
    assert reconciled["finished_at"] is not None
    assert reconciled["stop_request_id"] is None
    assert reconciled["stages"][0]["state"] == "interrupted"
    assert workspace.reader.status(run_id=run_id).payload == reconciled
    assert {row["name"] for row in workspace.reader.read(record="logs", run_id=run_id).payload["logs"]} >= {
        "stdout", "stderr",
    }
    assert len(workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]) == 1

    retry = workspace.start(**continuation)
    workspace.wait(retry)
    assert workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint).payload == {
        "checkpoint_id": checkpoint,
    }


def test_one_continuation_can_overlap_initialization_and_evaluate(workspace):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    components = training({"gate": "continue"})
    relationship = {
        "origin_run_id": origin,
        "link_kind": "continuation",
        "link_checkpoint_id": checkpoint,
    }
    gate = Barrier(2)

    def submit(request_id):
        gate.wait(timeout=10)
        try:
            return workspace.start(request_id=request_id, components=components, **relationship)
        except Error as error:
            return error

    requests = ["continuation-a", "continuation-b"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(submit, requests))
    [(winner, continue_run)] = [(key, value) for key, value in zip(requests, outcomes)
                               if isinstance(value, int)]
    [refusal] = [value for value in outcomes if isinstance(value, Error)]
    assert refusal.code == "continuation_busy"
    workspace.entered("continue", run_id=continue_run)
    replay = workspace.store.start(
        request_id=winner,
        project_root=workspace.project / "unavailable-now",
        **workspace.start_args(components=list(reversed(components)), **relationship),
    )
    assert replay.payload == {"run_id": continue_run}

    initialization_inputs = [
        {"checkpoint_id": checkpoint, "component_name": name} for name in ("aux_model", "model")
    ]
    initialize = workspace.start(
        components=training({"gate": "initialize"}, component("aux_model", "model")),
        link_kind="initialization", initialization_inputs=initialization_inputs[::-1],
    )
    workspace.entered("initialize", run_id=initialize)
    evaluation_run = workspace.start(
        plan="evaluate",
        components=[evaluator("measure", construct_gate="eval-constructor", gate="measure", measure=True)],
        evaluation_input=inputs("checkpoint", input_checkpoint_id=checkpoint),
    )
    workspace.entered("eval-constructor", run_id=evaluation_run)
    assert workspace.reader.status(run_id=evaluation_run).payload["stages"] == [
        {"kind": "evaluate", "state": "pending"},
    ]
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)

    workspace.release("continue")
    workspace.wait(continue_run)
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)
    initialized = workspace.reader.read(record="run", run_id=initialize).payload
    assert initialized["origin_run_id"] is None
    assert initialized["initialization_inputs"] == [
        {"run_id": initialize, **item} for item in initialization_inputs
    ]
    assert json.loads(workspace.log(initialize, "link")) == {
        "link_kind": "initialization", "initialization_inputs": initialization_inputs,
    }
    for item in initialization_inputs:
        name = f"initialized/{item['component_name']}/{item['checkpoint_id']}"
        assert workspace.log(initialize, name) == b"checkpoint state"
    workspace.release("initialize")
    workspace.wait(initialize)
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)

    workspace.release("eval-constructor")
    workspace.entered("measure", run_id=evaluation_run)
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)
    workspace.release("measure")
    workspace.wait(evaluation_run)
    assert workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint).payload == {
        "checkpoint_id": checkpoint,
    }


@pytest.mark.parametrize("deletion_first", [True, False], ids=["deletion-first", "selection-first"])
def test_train_selection_and_state_deletion_use_the_same_boundary(workspace, deletion_first):
    run_id = workspace.start(
        plan="train_then_evaluate",
        components=training(
            {"gate": "ready-to-select", "select": ["measure"]},
            evaluator("measure", gate="measuring", measure=True),
        ),
    )
    workspace.entered("ready-to-select", run_id=run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    if deletion_first:
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
        workspace.release("ready-to-select")
        final = workspace.wait(run_id, state="failed")
        assert final["stages"][0]["state"] == "failed"
        assert final["stages"][1] == {"kind": "evaluate", "state": "skipped"}
        assert not (workspace.control / "measuring.entered").exists()
    else:
        workspace.release("ready-to-select")
        workspace.entered("measuring", run_id=run_id)
        with rejected("invalid_request"):
            workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
        stage = workspace.reader.read(record="run", run_id=run_id).payload["stages"][1]
        assert stage["state"] == "running" and stage["input_checkpoint_id"] == checkpoint_id
        assert json.loads(workspace.log(run_id, "evaluators")) == ["measure"]
        workspace.release("measuring")
        workspace.wait(run_id)
        workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
