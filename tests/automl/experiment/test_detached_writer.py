"""Exercise acceptance rendezvous, liveness evidence, and pipe capture."""

import fcntl
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import pytest

from automl.experiment import Error, Store
from automl.experiment import lifecycle, source
from automl.experiment.database import Database
from automl.paths import store_work_directory


_COMPONENTS = """
import os

class Data:
    def __init__(self, settings):
        pass

class Model(Data):
    pass

class Trainer(Data):
    def run(self, components):
        from automl.runtime import record_log
        for index in range(32):
            os.write(1, b"o" * 16384)
            os.write(2, b"e" * 16384)
            record_log(f"index-{index}", str(index).encode("utf-8"))
"""

_CHILD_SPAWN_FAILURE = """
import sys
from automl.experiment import writer

def cannot_spawn(*args, **kwargs):
    raise OSError("Test child interpreter could not start.")

writer.subprocess.Popen = cannot_spawn
store, run_id, launch_id, ready = sys.argv[1:]
writer.main(store, int(run_id), launch_id, int(ready))
"""


@pytest.fixture
def job(tmp_path):
    mock = Path(__file__).resolve().parents[3] / "data" / "mock"
    (mock / "store").mkdir(parents=True, exist_ok=True)
    project = tmp_path / "project"
    source = project / "src"
    source.mkdir(parents=True)
    (source / "parts.py").write_text(_COMPONENTS, encoding="utf-8")
    components = [
        {"name": role, "role": role, "class_name": f"parts.{role.title()}"}
        for role in ("data", "model", "trainer")
    ]
    with TemporaryDirectory(prefix="writer-contract-", dir=mock / "store") as directory:
        database = Database(directory)
        store = Store(directory)
        try:
            yield database, store, {"project_root": project, "plan": "train", "components": components}
        finally:
            work = store_work_directory(directory)
            if work.exists():
                shutil.rmtree(work)


def _log(store, run_id, name):
    logs = store.read(record="logs", run_id=run_id, request_id=f"logs:{run_id}").payload["logs"]
    log_id = next(log["log_id"] for log in logs if log["name"] == name)
    result = store.read(record="log", log_id=log_id, request_id=f"log:{log_id}")
    return result.blobs[result.payload["digest"]]


def _wait_for_release(file):
    deadline = time.monotonic() + 10
    with file.open("r+b") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    pytest.fail("The rolled-back writer still owns its liveness lock.")
                time.sleep(0.02)


def test_rollback_after_writer_readiness_allows_same_request_and_run_id(job, monkeypatch):
    database, store, settings = job
    real_launch = lifecycle.launch_writer
    attempts = []

    def reject_after_ready(database, run_id, request_id, external_corpora, launch_id):
        real_launch(database, run_id, request_id, external_corpora, launch_id)
        workspace = lifecycle.launch_workspace(database.root, run_id, launch_id)
        attempts.append(workspace)
        assert json.loads((workspace / "writer.json").read_text())["pid"] > 0
        assert not database.path.exists()
        raise Error("invalid_config", "Reject after the writer reports readiness.")

    request_id = "first\x00試行"
    monkeypatch.setattr(lifecycle, "launch_writer", reject_after_ready)
    with pytest.raises(Error, match="reports readiness"):
        store.start(request_id=request_id, **settings)
    assert not database.path.exists()

    monkeypatch.setattr(lifecycle, "launch_writer", real_launch)
    run_id = store.start(request_id=request_id, **settings).payload["run_id"]
    assert run_id == 1
    assert store.wait(run_id=run_id, request_id="wait", timeout=10).payload["state"] == "succeeded"
    assert store.start(request_id=request_id, **settings).payload == {"run_id": run_id}
    with database.transaction() as db:
        launch_id = db.execute("SELECT launch_id FROM runs WHERE id = ?", (run_id,)).fetchone()[0]
    assert lifecycle.launch_workspace(database.root, run_id, launch_id) != attempts[0]
    _wait_for_release(attempts[0] / "writer.json")
    assert not (attempts[0] / "project").exists()


def _deferred_start(store, settings, monkeypatch):
    queued = []
    real_launch = lifecycle.launch_writer
    monkeypatch.setattr(lifecycle, "launch_writer", lambda *args: queued.append(args))
    run_id = store.start(request_id="deferred", **settings).payload["run_id"]
    return run_id, real_launch, queued[0]


def test_start_committed_stop_prevents_child_creation(job, monkeypatch):
    database, store, settings = job
    run_id, real_launch, queued = _deferred_start(store, settings, monkeypatch)
    launch_id = queued[-1]
    assert not lifecycle.writer_exited(database.root, run_id, launch_id)
    assert store.status(run_id=run_id, request_id="pending").payload["state"] == "accepted"
    store.stop(run_id=run_id, request_id="already-stopped")

    with database.transaction(write=True):
        real_launch(*queued)
    final = store.wait(run_id=run_id, request_id="wait", timeout=10).payload
    assert final["state"] == "interrupted"
    assert final["stages"] == [{"kind": "train", "state": "skipped"}]
    workspace = lifecycle.launch_workspace(database.root, run_id, launch_id)
    assert not (workspace / "project").exists()
    assert _log(store, run_id, "stdout") == _log(store, run_id, "stderr") == b""


def test_recovery_waits_until_last_process_liveness_is_released(job, monkeypatch):
    database, store, settings = job
    run_id, _, queued = _deferred_start(store, settings, monkeypatch)
    launch_id = queued[-1]
    workspace = lifecycle.launch_workspace(database.root, run_id, launch_id)
    workspace.mkdir(parents=True)
    (workspace / "stdout").write_bytes(b"before writer loss")
    with lifecycle.open_workspace(workspace) as directory_fd, (workspace / "writer.json").open("x+b") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        identity = lifecycle.liveness_identity(database.root, run_id, launch_id, directory_fd, writer)
        writer.write(json.dumps({**identity, "pid": os.getpid()}).encode("ascii"))
        writer.flush()
        child = os.dup(writer.fileno())
    try:
        # The original writer descriptor has gone away, but a child retained
        # the same open file description during spawn.
        assert not lifecycle.writer_exited(database.root, run_id, launch_id)
        assert store.status(run_id=run_id, request_id="remaining-child").payload["state"] == "accepted"
    finally:
        os.close(child)
    assert lifecycle.writer_exited(database.root, run_id, launch_id)
    assert store.status(run_id=run_id, request_id="confirmed-dead").payload["state"] == "interrupted"
    assert _log(store, run_id, "stdout") == b"before writer loss"
    assert _log(store, run_id, "stderr") == b""


def test_unlocked_record_must_match_store_run_and_launch(job, monkeypatch):
    database, store, settings = job
    run_id, _, queued = _deferred_start(store, settings, monkeypatch)
    launch_id = queued[-1]
    workspace = lifecycle.launch_workspace(database.root, run_id, launch_id)
    workspace.mkdir(parents=True)
    with lifecycle.open_workspace(workspace) as directory_fd, (workspace / "writer.json").open("x+b") as writer:
        identity = lifecycle.liveness_identity(database.root, run_id, launch_id, directory_fd, writer)
        for key, wrong_value in {
            "store_path_digest": "0" * 64,
            "run_id": run_id + 1,
            "launch_id": "0" * 32,
        }.items():
            writer.seek(0)
            writer.write(json.dumps({**identity, key: wrong_value, "pid": os.getpid()}).encode("ascii"))
            writer.truncate()
            writer.flush()
            assert store.status(run_id=run_id, request_id=key).payload["state"] == "accepted"


def test_writer_drains_both_pipes_while_serving_child_requests(job):
    _, store, settings = job
    run_id = store.start(request_id="long-logs", **settings).payload["run_id"]
    assert store.wait(run_id=run_id, request_id="wait", timeout=30).payload["state"] == "succeeded"
    assert _log(store, run_id, "stdout") == b"o" * (32 * 16384)
    assert _log(store, run_id, "stderr") == b"e" * (32 * 16384)
    assert _log(store, run_id, "index-31") == b"31"


@pytest.mark.parametrize("readiness", [False, True])
def test_writer_startup_failure_respects_acceptance_boundary(job, readiness, monkeypatch):
    database, store, settings = job
    real_command = source.process_command

    def fail_writer_or_child(module, *args):
        command = real_command(module, *args)
        if module != "automl.experiment.writer":
            return command
        script = _CHILD_SPAWN_FAILURE if readiness else "raise SystemExit(9)"
        return [*command[:4], "-c", script, *map(str, args)]

    monkeypatch.setattr(source, "process_command", fail_writer_or_child)
    if not readiness:
        with pytest.raises(Error, match="did not record its liveness") as rejected:
            store.start(request_id="writer-missing", **settings)
        assert rejected.value.code == "invalid_config"
        assert not database.path.exists()
        return

    run_id = store.start(request_id="child-missing", **settings).payload["run_id"]
    final = store.wait(run_id=run_id, request_id="wait", timeout=10).payload
    assert final["state"] == "failed"
    assert final["stages"] == [{"kind": "train", "state": "skipped"}]
    run = Store(database.root, read_only=True).read(record="run", run_id=run_id).payload
    assert run["python_implementation"] is None and run["python_version"] is None
    assert _log(store, run_id, "stdout") == _log(store, run_id, "stderr") == b""
