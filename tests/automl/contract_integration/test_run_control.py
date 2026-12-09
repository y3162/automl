"""Public recovery and protection operations on real executions."""

import json
import os
from pathlib import Path
import shutil
import signal
import time

import pytest

from automl.experiment import Error, Store
from automl.experiment import public
from automl.experiment.database import Database
from automl.experiment.manager import shutdown

from .support import process_is_live, rejected, training
from .test_supervision import _instrument_writer


_OPERATOR = {"actor": "cpu-test", "reason": "exercise the recorded decision"}
_DECISION = "The target launch has been isolated for this test."


def _inspect(reader, run_id):
    return reader.read(record="run_control", run_id=run_id).payload


def _kill_writer(child):
    assert process_is_live(child["ppid"])
    os.kill(child["ppid"], signal.SIGKILL)
    deadline = time.monotonic() + 10
    while any(process_is_live(child[field]) for field in ("pid", "ppid")):
        assert time.monotonic() < deadline, "The writer or child outlived the SIGKILL test"
        time.sleep(.02)


def test_recovery_with_lost_mark_preserves_independent_holds(workspace):
    store, reader = workspace.store, workspace.reader
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    relationship = dict(origin_run_id=origin, link_kind="continuation", link_checkpoint_id=checkpoint)
    run_id = workspace.start(components=training({"gate": "lost", "verify": True}), **relationship)
    child = workspace.entered("lost", run_id=run_id)
    gate = _inspect(reader, run_id)
    mark = Path(child["cwd"]).parent / "writer.json"
    assert gate["liveness"]["state"] == "locked"
    assert gate["liveness"]["record"]["pid"] == child["ppid"]
    with rejected("writer_active"):
        store.recover_run(target=gate["target"], request_id="recover", decision=_DECISION, **_OPERATOR)

    _kill_writer(child)
    corrupt = b'{"incomplete":'
    original_mark = mark.read_bytes()
    mark.write_bytes(corrupt)
    try:
        assert store.status(run_id=run_id, request_id="normal-observation").payload["state"] == "running"
        with rejected("continuation_busy"):
            workspace.start(**relationship)
        with rejected("invalid_request"):
            store.delete_checkpoint_state(checkpoint_id=checkpoint, request_id="delete")
        before = _inspect(reader, run_id)
        assert before["liveness"] == {"state": "unavailable", "reason": "invalid"}
        own_checkpoint = workspace.checkpoint(run_id)
        assert before["checkpoint_protections"] == [
            {"checkpoint_id": checkpoint, "execution_reasons": ["continuation"], "operator_request_id": None},
            {"checkpoint_id": own_checkpoint, "execution_reasons": ["evaluation_record"], "operator_request_id": None},
        ]
        recovery_args = dict(
            target=before["target"], decision=_DECISION, evidence=["Writer and child exited after SIGKILL."],
            request_id="recover", **_OPERATOR,
        )
        response = store.recover_run(**recovery_args).payload
    finally:
        mark.write_bytes(original_mark)

    assert response["activation"]["from"] == 2 and response["activation"]["to"] == 3
    assert response["recovery_observation"] == {
        "liveness": {"state": "unavailable", "reason": "invalid"},
        "completed_by": "store_terminal_fence", "process_exit_confirmed": False,
        "log_handling": "no_reconciled_capture",
    }
    assert response["after"]["status"]["state"] == "interrupted"
    assert reader.status(run_id=run_id).payload["recovery_request_id"] == "recover"
    assert reader.read(record="run", run_id=run_id).payload["recovery_request_id"] == "recover"
    names = {item["name"] for item in reader.read(record="logs", run_id=run_id).payload["logs"]}
    assert names == {"link", "linked_state"}
    assert store.recover_run(**recovery_args).payload == response

    parked = _inspect(reader, run_id)
    assert parked["checkpoint_protections"] == [
        {"checkpoint_id": saved, "execution_reasons": [], "operator_request_id": "recover"}
        for saved in (checkpoint, own_checkpoint)
    ]
    assert parked["continuation"] == {
        "checkpoint_id": checkpoint, "held_by_execution": False, "operator_request_id": "recover",
    }
    with rejected("continuation_busy"):
        workspace.start(**relationship)

    release_args = dict(target=parked["target"], release_continuation=True,
                        request_id="release-continuation", **_OPERATOR)
    released = store.release_protection(**release_args).payload
    assert released["after"]["continuation"]["operator_request_id"] is None
    assert released["before"]["checkpoint_protections"] == released["after"]["checkpoint_protections"]
    assert store.release_protection(**release_args).payload == released
    with rejected("target_changed"):
        store.release_protection(target=parked["target"], request_id="stale-release",
                                 checkpoint_ids=[checkpoint], **_OPERATOR)

    successor = workspace.start(components=training({"gate": "successor"}), **relationship)
    workspace.entered("successor", run_id=successor)
    latest = _inspect(reader, run_id)
    with rejected("invalid_request"):
        store.release_protection(target=latest["target"], request_id="wrong-release",
                                 checkpoint_ids=[checkpoint + own_checkpoint], **_OPERATOR)
    hold_removed = store.release_protection(
        target=latest["target"], checkpoint_ids=[checkpoint], request_id="release-original", **_OPERATOR,
    ).payload
    assert hold_removed["after"]["checkpoint_protections"] == [
        {"checkpoint_id": own_checkpoint, "execution_reasons": [], "operator_request_id": "recover"},
    ]
    with rejected("invalid_request"):
        store.delete_checkpoint_state(checkpoint_id=checkpoint, request_id="delete")
    workspace.release("successor")
    workspace.wait(successor)
    assert reader.read(record="checkpoint", checkpoint_id=checkpoint).blobs
    store.delete_checkpoint_state(checkpoint_id=checkpoint, request_id="delete")
    assert reader.read(record="checkpoint", checkpoint_id=checkpoint).payload["state_digest"] is None
    assert reader.read(record="checkpoint", checkpoint_id=own_checkpoint).blobs

    first = reader.read(record="run_control_history", run_id=run_id, limit=1).payload
    assert first["run_control_history"] == [response]
    rest = reader.read(
        record="run_control_history", run_id=run_id, after=first["page"]["next_after"],
        through=first["page"]["through"],
    ).payload
    assert rest["run_control_history"] == [released, hold_removed]
    assert rest["page"]["next_after"] is None


def test_explicit_recovery_can_bypass_damaged_capture(workspace):
    store, reader = workspace.store, workspace.reader
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    run_id = workspace.start(
        components=training({"gate": "capture"}), origin_run_id=origin,
        link_kind="continuation", link_checkpoint_id=checkpoint,
    )
    child = workspace.entered("capture", run_id=run_id)
    directory = Path(child["cwd"]).parent
    stdout = directory / "stdout"
    deadline = time.monotonic() + 10
    while not stdout.is_file() or b"checkpoint recorded" not in stdout.read_bytes():
        assert time.monotonic() < deadline, "The writer did not capture the child's stdout"
        time.sleep(.02)
    _kill_writer(child)
    saved = directory / "saved-stdout"
    stdout.rename(saved)
    stdout.symlink_to(saved)
    try:
        before = _inspect(reader, run_id)
        assert before["liveness"]["state"] == "released"
        args = dict(target=before["target"], request_id="bypass", decision=_DECISION, **_OPERATOR)
        with rejected("invalid_store"):
            store.recover_run(**args)
        after_failure = _inspect(reader, run_id)
        assert after_failure["schema_version"] == 2
        assert after_failure["status"]["state"] == "running"
        assert reader.read(record="run_control_history", run_id=run_id).payload["run_control_history"] == []
        applied = store.recover_run(
            capture_output=False, retain_input_protections=False, retain_continuation=False, **args,
        ).payload
        assert applied["recovery_observation"]["process_exit_confirmed"] is False
        assert applied["recovery_observation"]["liveness"]["state"] == "released"
        assert applied["after"]["status"]["state"] == "interrupted"
        logs = reader.read(record="logs", run_id=run_id).payload["logs"]
        assert {item["name"] for item in logs} == {"link", "linked_state"}
        assert applied["after"]["continuation"]["operator_request_id"] is None
        assert applied["after"]["checkpoint_protections"] == []
        assert reader.read(record="checkpoint", checkpoint_id=checkpoint).blobs
        assert store.delete_checkpoint_state(checkpoint_id=checkpoint, request_id="delete").payload == {
            "checkpoint_id": checkpoint,
        }
    finally:
        stdout.unlink()
        saved.rename(stdout)


def test_recovery_preserves_captured_pre_child_failure(workspace, monkeypatch):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    script = """
import os
import sys
from pathlib import Path
from automl.experiment import launch_diagnostics, writer

def fail_child(*args, **kwargs):
    raise OSError("test recovery composition child spawn")

def lose_writer_before_commit(captured):
    assert captured["phase"] == "spawn_child"
    Path(sys.argv[1]).touch()
    os._exit(91)

writer.subprocess.Popen = fail_child
launch_diagnostics.prepare = lose_writer_before_commit
"""
    loss_marker = workspace.control / "diagnosis-before-terminal"
    _instrument_writer(monkeypatch, script, loss_marker)
    run = workspace.start(origin_run_id=origin, link_kind="continuation", link_checkpoint_id=checkpoint)
    deadline = time.monotonic() + 10
    while (before := _inspect(workspace.reader, run))["liveness"]["state"] != "released":
        assert time.monotonic() < deadline, "Writer did not publish its liveness or exit after capturing the error"
        time.sleep(.02)
    assert loss_marker.exists(), "The writer did not reach the injected exit after capturing the error"
    assert before["status"]["state"] == "accepted"

    args = dict(target=before["target"], request_id="recover-failure", decision=_DECISION, **_OPERATOR)
    recovered = workspace.store.recover_run(**args).payload
    assert recovered["recovery_observation"] == {
        "liveness": {"state": "matched_release"}, "completed_by": "matched_liveness_release",
        "process_exit_confirmed": True, "log_handling": "normal_reconciliation",
    }
    assert recovered["after"]["status"]["state"] == "failed"
    assert workspace.reader.status(run_id=run).payload["recovery_request_id"] == "recover-failure"
    assert workspace.store.recover_run(**args).payload == recovered

    from automl.experiment.lifecycle import launch_workspace

    shutil.rmtree(launch_workspace(workspace.directory, run, before["target"]["launch_id"]))
    stored = workspace.reader.read(record="launch_diagnostic", run_id=run)
    assert stored.payload["phase"] == "spawn_child"
    assert stored.payload["exception_message"] == "test recovery composition child spawn"
    assert b"OSError: test recovery composition child spawn" in stored.blobs[stored.payload["traceback_digest"]]
    assert workspace.log(run, "stdout") == workspace.log(run, "stderr") == b""
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(checkpoint_id=checkpoint, request_id="delete-input")


def test_activation_and_replay_across_alias_and_copy(workspace, tmp_path, monkeypatch, request):
    store, reader = workspace.store, workspace.reader
    run_id = workspace.start()
    workspace.wait(run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    original = _inspect(reader, run_id)
    data = dict(target=original["target"], checkpoint_ids=[checkpoint_id], request_id="pin", **_OPERATOR)
    save_response = public._save_response

    def fail_final_receipt(db, request_id, payload):
        save_response(db, request_id, payload)
        raise OSError("test receipt failure before commit")

    with monkeypatch.context() as failure:
        failure.setattr(public, "_save_response", fail_final_receipt)
        with pytest.raises(Error, match="test receipt failure before commit"):
            store.protect_checkpoints(**data)
    assert _inspect(reader, run_id) == original
    assert reader.read(record="run_control_history", run_id=run_id).payload["run_control_history"] == []

    alias = tmp_path / "store-alias"
    alias.symlink_to(workspace.directory, target_is_directory=True)
    pinned = Store(alias).protect_checkpoints(**data).payload
    assert store.protect_checkpoints(**data).payload == pinned
    assert pinned["after"]["checkpoint_protections"][0]["operator_request_id"] == "pin"

    database = Database(workspace.directory)
    database.quiesce()
    copied_dir = tmp_path / "copied-store"
    shutil.copytree(workspace.directory, copied_dir)
    request.addfinalizer(lambda: shutdown(copied_dir))
    copied = Store(copied_dir)
    # The logical history and held checkpoint travel with a supported copy.
    copied_state = _inspect(copied, run_id)
    assert copied_state["project_id"] == original["project_id"]
    assert copied_state["target"]["store_id"] != original["target"]["store_id"]
    assert copied_state["checkpoint_protections"] == pinned["after"]["checkpoint_protections"]
    assert copied.read(record="run_control_history", run_id=run_id).payload == {"run_control_history": [pinned]}
    with rejected("target_changed"):
        copied.protect_checkpoints(**data)
    with rejected("invalid_request"):
        copied.delete_checkpoint_state(checkpoint_id=checkpoint_id, request_id="delete-in-copy")
    release = copied.release_protection(target=copied_state["target"], checkpoint_ids=[checkpoint_id],
                                        request_id="release-in-copy", **_OPERATOR).payload
    assert release["after"]["checkpoint_protections"] == []
    copied.delete_checkpoint_state(checkpoint_id=checkpoint_id, request_id="delete-in-copy")
    with rejected("invalid_request"):
        store.delete_checkpoint_state(checkpoint_id=checkpoint_id, request_id="delete-in-origin")
    assert reader.read(record="checkpoint", checkpoint_id=checkpoint_id).blobs

    database.quiesce()
    replacement = workspace.directory / "replacement.duckdb"
    shutil.copyfile(database.path, replacement)
    replacement.replace(database.path)
    replaced_state = _inspect(reader, run_id)
    assert replaced_state["target"]["store_id"] != original["target"]["store_id"]
    assert replaced_state["checkpoint_protections"] == pinned["after"]["checkpoint_protections"]
    with rejected("target_changed"):
        store.protect_checkpoints(**data)


def test_activation_requires_exact_isolation_of_other_unconfirmed_launch(workspace):
    origin = workspace.start()
    workspace.wait(origin)
    checkpoint = workspace.checkpoint(origin)
    peer = workspace.start(components=training({"gate": "peer"}))
    child = workspace.entered("peer", run_id=peer)
    peer_target = _inspect(workspace.reader, peer)["target"]
    _kill_writer(child)
    mark = Path(child["cwd"]).parent / "writer.json"
    original_mark = mark.read_bytes()
    mark.write_bytes(b"broken liveness")
    try:
        target = _inspect(workspace.reader, origin)["target"]
        pin = dict(target=target, checkpoint_ids=[checkpoint], request_id="pin", **_OPERATOR)
        with rejected("legacy_writer_unconfirmed"):
            workspace.store.protect_checkpoints(**pin)
        evidence = ["Both processes of the peer launch exited after SIGKILL in this test."]
        with rejected("legacy_writer_unconfirmed"):
            workspace.store.protect_checkpoints(
                evidence=evidence, isolated_legacy_launches=[{"run_id": peer, "launch_id": "0" * 32}], **pin,
            )
        assert _inspect(workspace.reader, origin)["schema_version"] == 2
        exact = {"run_id": peer, "launch_id": peer_target["launch_id"]}
        accepted = workspace.store.protect_checkpoints(
            evidence=evidence, isolated_legacy_launches=[exact], **pin,
        ).payload
        assert accepted["activation"]["other_launches"] == [
            {**exact, "liveness": {"state": "unavailable", "reason": "invalid"}},
        ]
        assert _inspect(workspace.reader, peer)["status"]["state"] == "running"
    finally:
        mark.write_bytes(original_mark)
