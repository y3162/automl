import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import pytest

from automl.experiment import Store
from automl.experiment import database as storage
from automl.experiment.database import Database

from .support import rejected, training


def _point(workspace, run_id):
    workspace.wait(run_id)
    return workspace.checkpoint(run_id)


def test_all_initialization_inputs_remain_protected_until_the_using_run_exits(workspace):
    first_state, second_state = "first weights", "second weights"
    first = _point(workspace, workspace.start(components=training({"state": first_state})))
    second = _point(workspace, workspace.start(components=training({"state": second_state})))
    inputs = [
        {"component_name": "model", "checkpoint_id": second},
        {"component_name": "data", "checkpoint_id": second},
        {"component_name": "model", "checkpoint_id": first},
    ]
    accepted = {"components": training({"initialization_gate": "before-read"}), "link_kind": "initialization"}
    using = workspace.start(request_id="init", initialization_inputs=inputs, **accepted)
    workspace.entered("before-read", run_id=using)
    assert workspace.start(request_id="init", initialization_inputs=inputs[::-1], **accepted) == using
    with rejected("request_conflict"):
        workspace.start(request_id="init", initialization_inputs=inputs[:1], **accepted)

    order = sorted(inputs, key=lambda item: (item["component_name"], item["checkpoint_id"]))
    reader = Store(workspace.directory, read_only=True)
    assert reader.read(record="run", run_id=using).payload["initialization_inputs"] == [
        {"run_id": using, **item} for item in order
    ]
    for checkpoint_id in (first, second):
        with rejected("invalid_request"):
            workspace.store.delete_checkpoint_state(request_id=f"delete-{checkpoint_id}", checkpoint_id=checkpoint_id)
        assert reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"]

    workspace.release("before-read")
    workspace.wait(using)
    assert json.loads(workspace.log(using, "link"))["initialization_inputs"] == order
    assert workspace.log(using, f"initialized/model/{first}") == first_state.encode()
    assert workspace.log(using, f"initialized/model/{second}") == second_state.encode()
    assert workspace.log(using, f"initialized/data/{second}") == second_state.encode()
    for checkpoint_id in (first, second):
        workspace.store.delete_checkpoint_state(request_id=f"delete-{checkpoint_id}", checkpoint_id=checkpoint_id)
        assert reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"] is None


def test_missing_initialization_input_rejects_the_whole_start(workspace):
    first_run = workspace.start()
    first = _point(workspace, first_run)
    second_run = workspace.start()
    second = _point(workspace, second_run)
    workspace.store.delete_checkpoint_state(request_id="delete-other", checkpoint_id=second)
    with rejected("invalid_request"):
        workspace.start(request_id="all-or-none", link_kind="initialization", initialization_inputs=[
            {"component_name": "data", "checkpoint_id": first},
            {"component_name": "model", "checkpoint_id": second},
        ])
    runs = workspace.reader.read(record="runs").payload["runs"]
    assert [run["run_id"] for run in runs] == [first_run, second_run]
    workspace.store.delete_checkpoint_state(request_id="delete-first", checkpoint_id=first)
    retried = workspace.start(request_id="all-or-none")
    workspace.wait(retried)


@pytest.mark.parametrize(("change", "code"), [("delete", "invalid_request"), ("replace", "invalid_store")])
def test_start_rechecks_the_input_after_unlocked_blob_verification(workspace, monkeypatch, change, code):
    original_run = workspace.start()
    checkpoint = _point(workspace, original_run)
    digest = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint).payload["state_digest"]
    observed, proceed = Event(), Event()
    verify = Database.observe_blob

    def pause_after_hash(database, candidate):
        result = verify(database, candidate)
        if candidate == digest and not observed.is_set():
            observed.set()
            assert proceed.wait(20), "The test did not release the start after verifying the state."
        return result

    monkeypatch.setattr(Database, "observe_blob", pause_after_hash)
    with ThreadPoolExecutor(max_workers=2) as pool:
        start = pool.submit(
            workspace.start, request_id="start-while-changing", link_kind="initialization",
            initialization_inputs=[{"checkpoint_id": checkpoint, "component_name": "model"}],
        )
        try:
            assert observed.wait(20), "The start did not verify its checkpoint before acceptance."
            judge = pool.submit(workspace.store.judge, request_id="unrelated", body="Concurrent write")
            judgment_id = judge.result(timeout=10).payload["judgment_id"]
            assert workspace.reader.read(record="judgment", judgment_id=judgment_id).payload["body"] == "Concurrent write"
            if change == "delete":
                delete = pool.submit(
                    workspace.store.delete_checkpoint_state, request_id="remove-during-start", checkpoint_id=checkpoint,
                )
                delete.result(timeout=10)
            else:
                path = workspace.directory / "blobs" / digest
                replacement = path.with_name("replacement")
                replacement.write_bytes(b"corrupt state")
                replacement.replace(path)
        finally:
            proceed.set()
        with rejected(code):
            start.result(timeout=20)

    runs = workspace.reader.read(record="runs").payload["runs"]
    assert [run["run_id"] for run in runs] == [original_run]


def test_deletion_before_internal_validation_registration_wins(workspace):
    run = workspace.start(components=training({"before_validation_registration": "before-register"}))
    workspace.entered("before-register", run_id=run)
    checkpoint_id = workspace.checkpoint(run)
    workspace.store.delete_checkpoint_state(request_id="delete-first", checkpoint_id=checkpoint_id)
    workspace.release("before-register")
    status = workspace.wait(run, state="failed")
    assert "state" in status["stages"][0]["reason"].lower()
    assert workspace.reader.read(record="evaluations", run_id=run).payload["evaluations"] == []


def test_unrelated_judgment_can_commit_during_delete_verification(workspace, monkeypatch):
    checkpoint_id = _point(workspace, workspace.start())
    record = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    digest = record.payload["state_digest"]
    observed, proceed = Event(), Event()
    open_blob = storage._open_blob

    @contextmanager
    def pause_state_read(directory, candidate):
        with open_blob(directory, candidate) as file:
            if candidate == digest and not observed.is_set():
                observed.set()
                assert proceed.wait(20), "The test did not release checkpoint verification."
            yield file

    monkeypatch.setattr(storage, "_open_blob", pause_state_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        deleted = pool.submit(workspace.store.delete_checkpoint_state, request_id="remove", checkpoint_id=checkpoint_id)
        try:
            assert observed.wait(20), "The deletion did not verify its checkpoint state."
            write = pool.submit(workspace.store.judge, request_id="unrelated", body="Concurrent write")
            judgment_id = write.result(timeout=10).payload["judgment_id"]
            judgment = workspace.reader.read(record="judgment", judgment_id=judgment_id)
            assert judgment.payload["body"] == "Concurrent write"
        finally:
            proceed.set()
        assert deleted.result(timeout=20).payload == {"checkpoint_id": checkpoint_id}
    assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"] is None


def test_internal_validation_registration_protects_state_during_and_after_training(workspace):
    run = workspace.start(components=training({"after_validation_registration": "registered", "exit_gate": "at-exit"}))
    workspace.entered("registered", run_id=run)
    checkpoint_id = workspace.checkpoint(run)
    [evaluation] = workspace.reader.read(record="evaluations", run_id=run).payload["evaluations"]
    assert evaluation["input_checkpoint_id"] == checkpoint_id
    delete = {"request_id": "validation-delete", "checkpoint_id": checkpoint_id}
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(**delete)

    workspace.release("registered")
    workspace.entered("at-exit", run_id=run)
    status = workspace.reader.status(run_id=run).payload
    assert status["state"] == "running"
    assert status["stages"][0]["state"] == "succeeded"
    with rejected("invalid_request"):
        workspace.store.delete_checkpoint_state(**delete)

    workspace.release("at-exit")
    workspace.wait(run)
    assert workspace.log(run, "validation_input") == b"checkpoint state"
    workspace.store.delete_checkpoint_state(**delete)
    assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"] is None
    result = workspace.reader.read(record="evaluation", evaluation_id=evaluation["evaluation_id"])
    assert result.payload["input_checkpoint_id"] == checkpoint_id
