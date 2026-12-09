"""Exercise separate Store locations and lost liveness evidence with real workers."""

import json
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory
import time

from automl.experiment import Store
from automl.experiment.database import Database

from .conftest import MOCK, Workspace
from .support import process_is_live, rejected, training


def _continuation(origin, checkpoint):
    return {
        "origin_run_id": origin, "link_kind": "continuation", "link_checkpoint_id": checkpoint,
    }


def _labelled_training(workspace, name):
    (workspace.project / "src/labelled.py").write_text("""
import sys

from fixture_components import Trainer as FixtureTrainer

class Trainer(FixtureTrainer):
    def run(self, components):
        print(self.settings["gate"], flush=True)
        print(self.settings["gate"], file=sys.stderr, flush=True)
        return super().run(components)
""", encoding="utf-8")
    parts = training({"gate": name, "state": name})
    parts[0]["class_name"] = "labelled.Trainer"
    return parts


def test_old_work_path_collision_keeps_copied_stores_independent(tmp_path):
    store_parent = MOCK / "store"
    store_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="store-isolation-", dir=store_parent) as path:
        case = Path(path)
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        a = Workspace(tmp_path / "a", case / "store/work/trial")
        b = Workspace(tmp_path / "b", case / "work/store/trial")
        try:
            origin = a.start(request_id="origin")
            a.wait(origin)
            checkpoint = a.checkpoint(origin)
            Database(a.directory).quiesce()
            shutil.copytree(a.directory, b.directory)
            alias_path = case / "alias"
            alias_path.symlink_to(a.directory, target_is_directory=True)
            alias = Store(alias_path)
            alternate = Store(case / "store/work/../work/trial")

            relationship = _continuation(origin, checkpoint)
            parts_a = _labelled_training(a, "from-A")
            parts_b = _labelled_training(b, "from-B")
            run_a = a.start(request_id="continue", components=parts_a, **relationship)
            run_b = b.start(request_id="continue", components=parts_b, **relationship)
            assert run_a == run_b
            entered_a = a.entered("from-A", run_id=run_a)
            entered_b = b.entered("from-B", run_id=run_b)
            assert entered_a["cwd"] != entered_b["cwd"]
            assert alias.start(
                request_id="continue", project_root=a.project,
                **a.start_args(components=parts_a, **relationship),
            ).payload == {"run_id": run_a}

            b.release("from-B")
            b.wait(run_b)
            assert b.log(run_b, "stdout") == b"from-B\ntraining checkpoint recorded\n"
            assert b.log(run_b, "stderr") == b"from-B\ntrainer diagnostic\n"
            b.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)

            status = alias.status(request_id="observe", run_id=run_a).payload
            assert status == alternate.status(request_id="observe", run_id=run_a).payload
            assert status["state"] == "running" and status["finished_at"] is None
            assert process_is_live(entered_a["pid"]) and process_is_live(entered_a["ppid"])
            with rejected("continuation_busy"):
                alternate.start(
                    request_id="another", project_root=a.project,
                    **a.start_args(components=parts_a, **relationship),
                )
            with rejected("invalid_request"):
                alias.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)
            logs = a.reader.read(record="logs", run_id=run_a).payload["logs"]
            assert {item["name"] for item in logs}.isdisjoint({"stdout", "stderr"})
            saved = a.reader.read(record="checkpoint", checkpoint_id=checkpoint)
            assert saved.blobs[saved.payload["state_digest"]] == b"checkpoint state"

            a.release("from-A")
            assert alternate.wait(request_id="complete", run_id=run_a, timeout=20).payload["state"] == "succeeded"
            assert a.log(run_a, "stdout") == b"from-A\ntraining checkpoint recorded\n"
            assert a.log(run_a, "stderr") == b"from-A\ntrainer diagnostic\n"
            alias.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)
        finally:
            try:
                a.close()
            finally:
                b.close()


def test_missing_or_copied_liveness_retains_state_occupancy_and_input(workspace):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    relationship = _continuation(origin, checkpoint)
    run = workspace.start(components=training({"gate": "held"}), **relationship)
    child = workspace.entered("held", run_id=run)
    before = workspace.reader.status(run_id=run).payload
    assert before["state"] == "running"

    def check_protected(label):
        assert workspace.store.status(request_id=f"status-{label}", run_id=run).payload == before
        with rejected("continuation_busy"):
            workspace.start(request_id=f"continue-{label}", **relationship)
        with rejected("invalid_request"):
            workspace.store.delete_checkpoint_state(request_id=f"delete-{label}", checkpoint_id=checkpoint)

    marker = Path(child["cwd"]).parent / "writer.json"
    original = marker.with_suffix(".saved")
    marker.rename(original)
    try:
        check_protected("missing")
        shutil.copyfile(original, marker)
        check_protected("copied")

        os.kill(child["ppid"], signal.SIGKILL)
        deadline = time.monotonic() + 10
        while any(process_is_live(child[key]) for key in ("pid", "ppid")) and time.monotonic() < deadline:
            time.sleep(.02)
        assert not any(process_is_live(child[key]) for key in ("pid", "ppid"))
        check_protected("both-exited")
    finally:
        original.replace(marker)

    valid = marker.read_bytes()
    wrong_type = {**json.loads(valid), "run_id": float(run)}
    try:
        marker.write_text(json.dumps(wrong_type), encoding="ascii")
        check_protected("float-run-id")
        marker.write_bytes(valid.ljust(1024, b" ") + b"trailing data")
        check_protected("invalid-trailing-content")
    finally:
        marker.write_bytes(valid)

    assert workspace.reader.status(run_id=run).payload == before
    reconciled = workspace.store.status(request_id="confirmed-exit", run_id=run).payload
    assert reconciled["state"] == "interrupted"
    assert workspace.log(run, "stdout") == b"training checkpoint recorded\n"
    assert workspace.log(run, "stderr") == b"trainer diagnostic\n"
    retry = workspace.start(**relationship)
    workspace.wait(retry)
    workspace.store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint)
