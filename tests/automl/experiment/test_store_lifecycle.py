"""Exercise store read boundaries, wait deadlines and preparation ownership."""

from contextlib import closing
import json
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import pytest

from automl.legacy_cli import main
from automl.experiment import Experiment, ExperimentError


@pytest.fixture
def experiment():
    base = Path("data/mock/store")
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base, prefix="store-lifecycle-") as directory:
        yield Experiment(Path(directory) / "store")


def _run(experiment, *, execution_host=None):
    branch = experiment.branch()
    with experiment.store.transaction(write=True) as db:
        return experiment.store.create_run(db, branch, {"plan": ["train"]}, execution_host=execution_host)


def test_missing_history_is_not_created_by_observers(experiment, capsys):
    with pytest.raises(ExperimentError, match="History database does not exist"):
        experiment.history()
    assert not experiment.root.exists()
    run = _run(experiment)
    evidence = experiment.root / "runs" / run
    evidence.mkdir(parents=True)
    (evidence / "stdout.log").write_bytes(b"old evidence")
    experiment.store.path.unlink()
    for operation in (experiment.status, experiment.wait, experiment.history, experiment.verify):
        with pytest.raises(ExperimentError, match="History database does not exist"):
            operation(run)
    for command in (["status", run], ["history"], ["verify"]):
        assert main(["--root", str(experiment.root), *command]) == 1
        assert json.loads(capsys.readouterr().err)["code"] == "not_found"
    with pytest.raises(ExperimentError, match="Existing experiment history database is missing"):
        experiment.branch()
    assert not experiment.store.path.exists()
    assert (evidence / "stdout.log").read_bytes() == b"old evidence"


def test_history_distinguishes_unsupported_format_from_current_schema_damage(experiment):
    _run(experiment)
    location = experiment.store.path
    with closing(sqlite3.connect(location)) as writer:
        version = writer.execute("PRAGMA user_version").fetchone()[0]
        writer.execute(f"PRAGMA user_version={version + 1}")
        with pytest.raises(ExperimentError) as unsupported:
            Experiment(experiment.root).history()
        assert unsupported.value.code == "unsupported_store"
        writer.execute(f"PRAGMA user_version={version}")
        writer.execute("DROP TABLE decision_inputs")
        writer.commit()
    with pytest.raises(ExperimentError) as damaged:
        Experiment(experiment.root).history()
    assert damaged.value.code == "invalid_store"
    assert "decision_inputs" in damaged.value.details["missing"]


@pytest.mark.parametrize("timeout", [0, 0.025])
def test_wait_deadline_bounds_first_database_observation(experiment, timeout):
    run = _run(experiment)
    fresh = Experiment(experiment.root)
    with closing(sqlite3.connect(experiment.store.path)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        before = time.monotonic()
        with pytest.raises(ExperimentError) as error:
            fresh.wait(run, timeout=timeout)
        assert time.monotonic() - before < 0.5
        assert error.value.code == "deadline_exceeded"
        assert error.value.details == {"operation": "wait", "run_id": run}
    assert fresh.wait(run, timeout=0)["status"] == "accepted"


def test_wait_keeps_last_observation_when_reconciliation_is_locked(experiment):
    run = _run(experiment, execution_host=socket.gethostname())
    directory = experiment.root / "runs" / run
    directory.mkdir(parents=True)
    (directory / "worker.exit").write_text("7\n")
    with closing(sqlite3.connect(experiment.store.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        before = time.monotonic()
        state = experiment.wait(run, timeout=0.025)
        assert time.monotonic() - before < 0.5
        assert state["status"] == "accepted" and state["state_confirmed"] is False
    assert experiment.wait(run, timeout=2)["error"]["details"]["exit_code"] == 7


def test_reclaim_only_proven_finished_preparation_pin(experiment):
    run = _run(experiment)
    store = experiment.store
    with store.transaction(write=True) as db:
        point = store.artifacts.save(db, run, "checkpoint", {"states": b"test"}, order=1)

    script = """
import os, sys
from automl.experiment.admission import prepare_run
from automl.experiment.store import Store
store = Store(sys.argv[1], existing=True)
with prepare_run(store) as (run, directory):
    with store.transaction(write=True) as db:
        store.artifacts.acquire(db, sys.argv[2], 'prepare:' + run)
    print(run, flush=True)
    sys.stdin.readline()
    os._exit(9)
"""
    with subprocess.Popen([sys.executable, "-c", script, str(store.root), point],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        name = child.stdout.readline().strip()
        try:
            assert name.startswith("R")
            assert experiment.delete_checkpoint(point) == {"checkpoint_id": point, "result": "in_use"}
        finally:
            child.communicate("exit\n", timeout=10)
        assert child.returncode == 9

    marker = store.root / ".preparing" / name
    original = marker.rename(marker.with_suffix(".original"))
    marker.write_bytes(original.read_bytes())
    copied = experiment.delete_checkpoint(point)
    assert copied["result"] == "in_use"
    assert [d["user"] for d in copied["diagnostics"]] == ["prepare:" + name]
    original.replace(marker)

    missing_owner = "prepare:R" + "0" * 32
    with store.transaction(write=True) as db:
        store.artifacts.acquire(db, point, missing_owner)
        store.artifacts.acquire(db, point, "other-user")
    blocked = experiment.delete_checkpoint(point)
    assert blocked["result"] == "in_use"
    assert [d["user"] for d in blocked["diagnostics"]] == [missing_owner]
    with store.transaction(write=True) as db:
        remaining = {row[0] for row in db.execute("SELECT user FROM checkpoint_users WHERE checkpoint_id=?", (point,))}
        assert remaining == {missing_owner, "other-user"}
        store.artifacts.release(db, missing_owner, point)
    assert experiment.delete_checkpoint(point)["result"] == "in_use"
    with store.transaction(write=True) as db:
        store.artifacts.release(db, "other-user", point)
    assert experiment.delete_checkpoint(point) == {"checkpoint_id": point, "result": "deleted"}
    assert experiment.delete_checkpoint(point) == {"checkpoint_id": point, "result": "deleted"}


def test_verify_follows_log_history_into_index_and_files(experiment):
    run = _run(experiment)
    store = experiment.store
    with store.transaction(write=True) as db:
        artifact = store.artifacts.save(db, run, "logs", {"stdout.log": b"kept"})
        path = store.artifacts.path(db, artifact, "stdout.log")
        event = store.event(db, run, "logs_saved", {"artifact_id": artifact, "files": ["stdout.log"]})
    assert store.verify(run)["issues"] == []
    with store.transaction(write=True) as db:
        db.execute("DELETE FROM artifacts WHERE id=?", (artifact,))
    for scope in (None, run):
        issue, = store.verify(scope)["issues"]
        assert (issue["item"], issue["event_id"], issue["artifact_id"]) == ("logs_saved", event, artifact)
    assert path.read_bytes() == b"kept"
    with store.transaction() as db:
        assert db.execute("SELECT 1 FROM artifacts WHERE id=?", (artifact,)).fetchone() is None
