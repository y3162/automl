"""Exercise deadline selection and receipt replay with independent processes."""

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from automl.experiment import lifecycle, operations, public

from .support import process_is_live, training


_WAITER = """
import json
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

from automl.experiment import Error, Store, operations

store_dir, control_dir, run_id, timeout, read_only = sys.argv[1:]
control = Path(control_dir)
store = Store(store_dir, read_only=read_only == 'True')
observe = store._database.observe
transaction = store._database.transaction
status_payload = operations.status_payload

@contextmanager
def track_observing(**fields):
    try:
        with observe(**fields) as conn:
            yield conn
    except Error as error:
        if getattr(error.__cause__, 'sqlite_errorcode', None) == sqlite3.SQLITE_BUSY:
            (control / 'wait-locked').touch()
        raise

def track_saving(**fields):
    if fields.get('write') and fields.get('lock_timeout') != 0:
        (control / 'wait-saving').touch()
    return transaction(**fields)

def track_state(conn, run_id):
    payload = status_payload(conn, run_id)
    state = payload['stages'][0]['state']
    (control / f'wait-saw-{state}').touch()
    return payload

store._database.observe = track_observing
store._database.transaction = track_saving
operations.status_payload = track_state
reply = store.wait(request_id='deadline', run_id=int(run_id), timeout=float(timeout))
print(json.dumps(reply.payload))
"""


@contextmanager
def _wait_process(workspace, run_id, timeout, *, read_only=False):
    args = [str(workspace.directory), str(workspace.control), str(run_id), str(timeout), str(read_only)]
    with subprocess.Popen([sys.executable, "-c", _WAITER, *args], cwd=workspace.project,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8") as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()


def _wait_for_marker(workspace, process, name):
    deadline = time.monotonic() + 10
    while not (workspace.control / name).exists():
        if process.poll() is not None:
            pytest.fail(f"wait exited before {name}: {process.communicate()}")
        if time.monotonic() >= deadline:
            pytest.fail(f"wait did not reach {name}")
        time.sleep(.015)


def _reply(process):
    output, errors = process.communicate(timeout=10)
    assert process.returncode == 0, errors
    return json.loads(output)


def test_wait_keeps_last_observation_when_terminal_commit_blocks_new_reads(workspace):
    run_id = workspace.start(components=training({"gate": "train", "exit_gate": "exit"}))
    workspace.entered("train", run_id=run_id)
    timeout = 3
    before_wait = datetime.now(timezone.utc)
    with _wait_process(workspace, run_id, timeout) as process:
        _wait_for_marker(workspace, process, "wait-saw-running")
        workspace.release("train")
        workspace.entered("exit", run_id=run_id)
        _wait_for_marker(workspace, process, "wait-saw-succeeded")

        # Hold a read transaction through the writer's real terminal commit.
        # The pending commit blocks new snapshots in the waiter process.
        db = (workspace.directory / "store.sqlite").as_uri()
        with closing(sqlite3.connect(f"{db}?mode=ro", uri=True, isolation_level=None)) as reader:
            assert reader.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            reader.execute("BEGIN")
            assert reader.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone() == ("running",)
            workspace.release("exit")
            _wait_for_marker(workspace, process, "wait-locked")
            _wait_for_marker(workspace, process, "wait-saving")
            assert process.poll() is None
            before_unlock = datetime.now(timezone.utc)
            reader.commit()
        timed = _reply(process)

    assert timed["run_id"] == run_id
    assert timed["state"] == "running"
    assert timed["stages"] == [{"kind": "train", "state": "succeeded"}]
    assert timed["finished_at"] is None
    assert timed["deadline_reached"] is True
    assert before_wait <= datetime.fromisoformat(timed["observed_at"]) < before_unlock
    final = workspace.reader.wait(run_id=run_id, timeout=10).payload
    assert final["state"] == "succeeded"
    assert final["deadline_reached"] is False
    assert datetime.fromisoformat(final["observed_at"]) >= before_unlock

    replay = subprocess.run([
        sys.executable, "-m", "automl", "--store", str(workspace.directory), "wait",
        "--run-id", str(run_id), "--timeout", str(float(timeout)), "--request-id", "deadline",
    ], capture_output=True, encoding="utf-8", check=True, timeout=10)
    assert json.loads(replay.stdout) == timed


@pytest.mark.parametrize("read_only", [False, True])
def test_wait_can_report_no_observation(workspace, read_only):
    run_id = workspace.start(components=training({"gate": "train"}))
    workspace.entered("train", run_id=run_id)
    with closing(sqlite3.connect(workspace.directory / "store.sqlite", isolation_level=None)) as blocker:
        blocker.execute("BEGIN EXCLUSIVE")
        with _wait_process(workspace, run_id, .2, read_only=read_only) as process:
            if not read_only:
                _wait_for_marker(workspace, process, "wait-saving")
                assert process.poll() is None
                blocker.commit()
            timed = _reply(process)

    assert timed == {
        "run_id": run_id, "state": None, "finished_at": None, "stop_request_id": None,
        "stages": None, "observed_at": None, "deadline_reached": True,
    }
    assert workspace.reader.status(run_id=run_id).payload["state"] == "running"
    with closing(sqlite3.connect(workspace.directory / "store.sqlite")) as reader:
        receipts = reader.execute("SELECT result FROM requests WHERE request_id = 'deadline'").fetchall()
    if read_only:
        assert receipts == []
    else:
        assert [json.loads(result) for (result,) in receipts] == [timed]
        assert workspace.store.wait(run_id=run_id, timeout=.2, request_id="deadline").payload == timed


def test_wait_discards_a_snapshot_completed_after_the_deadline(workspace, monkeypatch):
    run_id = workspace.start()
    workspace.wait(run_id)
    elapsed = 0
    status_payload = operations.status_payload

    def read_after_deadline(conn, run_id):
        nonlocal elapsed
        elapsed = 2
        return status_payload(conn, run_id)

    monkeypatch.setattr(public, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(operations, "status_payload", read_after_deadline)
    timed = workspace.reader.wait(run_id=run_id, timeout=1).payload
    assert elapsed == 2
    assert timed["state"] is None
    assert timed["observed_at"] is None
    assert timed["deadline_reached"] is True


def test_wait_keeps_observation_when_exit_log_preparation_crosses_deadline(workspace, monkeypatch):
    run_id = workspace.start(components=training({"gate": "train"}))
    child = workspace.entered("train", run_id=run_id)
    os.kill(child["ppid"], signal.SIGKILL)
    deadline = time.monotonic() + 10
    while any(process_is_live(child[key]) for key in ("pid", "ppid")):
        assert time.monotonic() < deadline, "The writer or its child survived"
        time.sleep(.02)

    elapsed = 0
    capture = lifecycle.captured_logs

    def capture_after_deadline(directory_fd):
        nonlocal elapsed
        elapsed = 2
        return capture(directory_fd)

    with monkeypatch.context() as simulated_clock:
        simulated_clock.setattr(public, "time", SimpleNamespace(monotonic=lambda: elapsed))
        simulated_clock.setattr(lifecycle, "captured_logs", capture_after_deadline)
        timed = workspace.store.wait(request_id="timed-recovery", run_id=run_id, timeout=1).payload

    assert elapsed == 2
    assert timed["state"] == "running"
    assert timed["observed_at"] is not None
    assert timed["deadline_reached"] is True
    assert workspace.reader.status(run_id=run_id).payload["state"] == "running"
    assert workspace.wait(run_id, state="interrupted")["deadline_reached"] is False
    assert workspace.store.wait(request_id="timed-recovery", run_id=run_id, timeout=1).payload == timed
