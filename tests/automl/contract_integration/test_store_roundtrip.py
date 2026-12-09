import json
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Store
from automl.experiment.database import Database
from automl.experiment.manager import shutdown
from automl.paths import store_work_directory

from .support import evaluator, inputs, rejected, training


def _query(directory, statement, parameters=()):
    with Database(directory, read_only=True).transaction() as db:
        return [tuple(row) for row in db.execute(statement, parameters)]


def test_rejected_requests_leave_no_store_or_receipt(workspace):
    path = Database(workspace.directory).path
    operations = [
        (workspace.store.read, {"record": "runs"}),
        (workspace.store.status, {"run_id": 1}),
        (workspace.store.wait, {"run_id": 1, "timeout": 0}),
        (workspace.store.stop, {"run_id": 1}),
        (workspace.store.delete_checkpoint_state, {"checkpoint_id": 1}),
    ]
    for operation, arguments in operations:
        with rejected("not_found"):
            operation(request_id="reusable", **arguments)
        assert not path.exists()
    with rejected("not_found"):
        workspace.store.judge(request_id="reusable", body="Review", corrects_id=1)
    assert not path.exists()
    with rejected("invalid_config"):
        workspace.start(request_id="reusable", components=[])
    assert not path.exists()

    body = "確認の記録\n意図した空白を残す  "
    judgment = workspace.store.judge(request_id="reusable", body=body)
    assert judgment.payload == {"judgment_id": 1}
    assert workspace.store.judge(request_id="reusable", body=body).payload == judgment.payload
    assert workspace.reader.read(record="judgment", judgment_id=1).payload["body"] == body
    with rejected("request_conflict"):
        workspace.store.judge(request_id="reusable", body=body.strip())
    with rejected("request_conflict"):
        workspace.store.read(request_id="reusable", record="runs")
    with rejected("invalid_request"):
        workspace.reader.judge(request_id="readonly", body=body)
    assert _query(workspace.directory, "SELECT request_id FROM requests") == [("reusable",)]
    assert _query(workspace.directory, "SELECT * FROM runs") == []


def test_status_and_wait_receipts_freeze_observation_but_read_only_reads_live_state(workspace):
    run_id = workspace.start(request_id="accepted", components=training({"gate": "train"}))
    workspace.entered("train", run_id=run_id)
    with rejected("invalid_request"):
        workspace.store.status(run_id=run_id)
    with rejected("invalid_request"):
        workspace.store.wait(request_id="bad-timeout", run_id=run_id, timeout=-1)

    status = workspace.store.status(request_id="status-during", run_id=run_id).payload
    zero = workspace.store.wait(request_id="zero", run_id=run_id, timeout=0).payload
    bounded = workspace.store.wait(request_id="brief", run_id=run_id, timeout=.5).payload
    assert status == {
        "run_id": run_id,
        "state": "running",
        "finished_at": None,
        "stop_request_id": None,
        "stages": [{"kind": "train", "state": "running"}],
    }
    for observation in (zero, bounded):
        assert {key: observation[key] for key in status} == status
        assert observation["observed_at"] is not None
        assert observation["deadline_reached"] is True
    entries = _query(workspace.directory, "SELECT request_id, operation, arguments FROM requests ORDER BY request_id")
    assert [(key, op) for key, op, _ in entries] == [
        ("accepted", "start"), ("brief", "wait"), ("status-during", "status"), ("zero", "wait"),
    ]
    assert {key: json.loads(args) for key, op, args in entries if op == "wait"} == {
        "brief": {"run_id": run_id, "timeout": .5},
        "zero": {"run_id": run_id, "timeout": 0},
    }
    workspace.release("train")
    final = workspace.reader.wait(run_id=run_id, timeout=20).payload
    assert final["state"] == "succeeded"
    assert workspace.store.status(request_id="status-during", run_id=run_id).payload == status
    assert workspace.store.wait(request_id="zero", run_id=run_id, timeout=0).payload == zero
    current = workspace.reader.wait(request_id="zero", run_id=run_id, timeout=0).payload
    assert current["observed_at"] is not None
    assert current["deadline_reached"] is final["deadline_reached"] is False
    assert {key: val for key, val in current.items() if key != "observed_at"} == {
        key: val for key, val in final.items() if key != "observed_at"
    }
    with rejected("request_conflict"):
        workspace.store.wait(request_id="zero", run_id=run_id, timeout=10)
    assert _query(workspace.directory, "SELECT request_id, operation, arguments FROM requests ORDER BY request_id") == entries


def test_replay_of_live_checkpoint_receipt_after_deletion(workspace):
    state = b"unique checkpoint"
    run_id = workspace.start(components=training({
        "gate": "saved", "state": state.decode(), "replay_checkpoint": True,
    }))
    workspace.entered("saved", run_id=run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    first = workspace.store.read(record="checkpoint", checkpoint_id=checkpoint_id, request_id="checkpoint")
    digest = sha256(state).hexdigest()
    assert first.payload["state_digest"] == digest
    assert first.payload["original_state_digest"] == digest
    assert first.blobs == {digest: state}
    blob = workspace.directory / "blobs" / digest
    assert blob.read_bytes() == state

    deleted = workspace.store.delete_checkpoint_state(checkpoint_id=checkpoint_id, request_id="remove")
    assert deleted.payload == {"checkpoint_id": checkpoint_id}
    assert workspace.store.delete_checkpoint_state(checkpoint_id=checkpoint_id,
                                                   request_id="remove-again").payload == deleted.payload
    assert not blob.exists()

    replay = workspace.store.read(record="checkpoint", checkpoint_id=checkpoint_id, request_id="checkpoint")
    fresh = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    assert replay.payload == first.payload
    assert replay.blobs == {digest: None}
    assert fresh.payload == {**first.payload, "state_digest": None}
    assert fresh.blobs == {}
    workspace.release("saved")
    workspace.wait(run_id)
    assert not blob.exists()
    assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload == fresh.payload
    assert [(row["process"], row["end_position"]) for row in fresh.payload["checkpoint_extents"]] == [(0, 1), (2, 1)]
    assert [(row["process"], row["position"]) for row in workspace.reader.read(
        record="usages", run_id=run_id).payload["usages"]] == [(2, 1), (0, 1), (0, 2)]

    for arguments in [
        {"link_kind": "continuation", "origin_run_id": run_id, "link_checkpoint_id": checkpoint_id},
        {"link_kind": "initialization",
         "initialization_inputs": [{"checkpoint_id": checkpoint_id, "component_name": "model"}]},
        {"plan": "evaluate", "components": [evaluator("measure")],
         "evaluation_input": inputs("checkpoint", input_checkpoint_id=checkpoint_id)},
    ]:
        with rejected("invalid_request"):
            workspace.start(request_id="deleted-checkpoint", **arguments)
    assert [row["run_id"] for row in workspace.reader.read(record="runs").payload["runs"]] == [run_id]


def test_retry_without_state_and_wrong_origin_follow_run_relations(workspace):
    failed = workspace.start(components=training({"fail_in_train": True}))
    workspace.wait(failed, state="failed")
    retry = workspace.start(origin_run_id=failed)
    workspace.wait(retry)
    relationship = workspace.reader.read(record="run", run_id=retry).payload
    assert relationship["origin_run_id"] == failed
    assert relationship["link_kind"] is None
    assert relationship["link_checkpoint_id"] is None
    assert relationship["initialization_inputs"] == []
    initialization_inputs = [{"checkpoint_id": workspace.checkpoint(failed), "component_name": "model"}]

    for fields in (
        {"origin_run_id": retry},
        {"origin_run_id": failed, "link_kind": "continuation", "link_checkpoint_id": workspace.checkpoint(retry)},
        {"origin_run_id": retry, "link_kind": "initialization", "initialization_inputs": initialization_inputs},
        {"origin_run_id": failed, "plan": "evaluate", "components": [evaluator("measure")],
         "evaluation_input": inputs("checkpoint", input_checkpoint_id=workspace.checkpoint(retry))},
    ):
        with rejected("invalid_request"):
            workspace.start(**fields)
    continued = workspace.start(origin_run_id=failed, link_kind="continuation",
                                link_checkpoint_id=workspace.checkpoint(failed))
    workspace.wait(continued)
    assert workspace.log(continued, "linked_state") == b"checkpoint state"
    initialized = workspace.start(link_kind="initialization", initialization_inputs=initialization_inputs)
    workspace.wait(initialized)
    assert json.loads(workspace.log(initialized, "link"))["initialization_inputs"] == initialization_inputs
    assert len(workspace.reader.read(record="runs").payload["runs"]) == 4


def test_copy_keeps_project_facts_receipts_and_retained_blobs(workspace):
    run_id = workspace.start(
        request_id="train-and-measure", plan="train_then_evaluate",
        components=training({"verify": True, "select": ["measure"]}, evaluator("measure", measure=True)),
    )
    workspace.wait(run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    [evaluation] = workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    evaluation_id = evaluation["evaluation_id"]
    call = workspace.reader.read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"][0]
    old = workspace.store.read(record="checkpoint", checkpoint_id=checkpoint_id, request_id="snapshot")
    digest = old.payload["state_digest"]
    workspace.store.delete_checkpoint_state(checkpoint_id=checkpoint_id, request_id="delete")
    assert workspace.store.read(record="checkpoint", checkpoint_id=checkpoint_id,
                                request_id="snapshot").blobs == old.blobs

    evidence = [
        {"kind": "run", "target_id": run_id},
        {"kind": "evaluation", "target_id": evaluation_id},
        {"kind": "checkpoint", "target_id": checkpoint_id},
    ]
    decision = workspace.store.judge(request_id="decision", body="Use this measured state", evidence=evidence)
    assert workspace.store.judge(request_id="decision", body="Use this measured state",
                                 evidence=list(reversed(evidence))).payload == decision.payload
    corrected = workspace.store.judge(request_id="corrected", body="Keep the comparison as evidence",
                                     corrects_id=decision.payload["judgment_id"])

    before_logs = workspace.reader.read(record="logs", run_id=run_id).payload["logs"]
    reads = [
        {"record": "runs"},
        {"record": "run", "run_id": run_id},
        {"record": "checkpoints", "run_id": run_id},
        {"record": "checkpoint", "checkpoint_id": checkpoint_id},
        {"record": "usages", "run_id": run_id},
        {"record": "usage", "run_id": run_id, "process": 0, "position": 2},
        {"record": "evaluations", "run_id": run_id},
        {"record": "evaluation", "evaluation_id": evaluation_id},
        {"record": "evaluation_calls", "run_id": run_id, "limit": 1},
        {"record": "evaluation_call", "evaluation_call_id": call["evaluation_call_id"]},
        {"record": "evaluation_blob", "evaluation_id": evaluation_id, "name": "echo/measure"},
        {"record": "measurement", "evaluation_id": evaluation_id, "version_id": "recipe/1", "sample_id": "alpha"},
        {"record": "versions"},
        {"record": "version", "version_id": "recipe/1"},
        {"record": "sample", "version_id": "recipe/1", "sample_id": "alpha"},
        {"record": "logs", "run_id": run_id},
        {"record": "log", "log_id": before_logs[0]["log_id"]},
        {"record": "judgments"},
        {"record": "judgment", "judgment_id": decision.payload["judgment_id"]},
        {"record": "judgment", "judgment_id": corrected.payload["judgment_id"]},
    ]
    originals = [workspace.reader.read(**arguments) for arguments in reads]
    project_id = _query(workspace.directory, "SELECT project_id FROM project")
    source = Database(workspace.directory)
    source.quiesce()
    with TemporaryDirectory(dir=workspace.directory.parent, prefix="contract-copy-") as destination:
        copied_dir = Path(destination) / "copy"
        copied_dir.mkdir()
        shutil.copyfile(source.path, copied_dir / source.path.name)
        shutil.copytree(workspace.directory / "blobs", copied_dir / "blobs")
        copy = Store(copied_dir, read_only=True)
        original_root = workspace.directory.rename(Path(destination) / "moved-original")
        try:
            assert _query(copied_dir, "SELECT project_id FROM project") == project_id
            for arguments, expected in zip(reads, originals):
                actual = copy.read(**arguments)
                assert actual.payload == expected.payload
                assert actual.blobs == expected.blobs
            replay = Store(copied_dir).read(record="checkpoint", checkpoint_id=checkpoint_id, request_id="snapshot")
            assert replay.payload == old.payload and replay.blobs == old.blobs
            assert (copied_dir / "blobs" / digest).read_bytes() == b"checkpoint state"
            assert copy.status(run_id=run_id).payload["state"] == "succeeded"
        finally:
            original_root.rename(workspace.directory)
            shutdown(copied_dir)
            shutil.rmtree(store_work_directory(copied_dir), ignore_errors=True)


@pytest.mark.parametrize("missing", [False, True], ids=["damaged", "absent"])
def test_invalid_blob_refuses_reads_and_admissions_without_receipts(workspace, missing):
    run_id = workspace.start()
    workspace.wait(run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    digest = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"]
    path = workspace.directory / "blobs" / digest
    original = path.read_bytes()
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"wrong checkpoint state")
    try:
        with rejected("invalid_store"):
            workspace.store.read(record="checkpoint", checkpoint_id=checkpoint_id, request_id="read-v")
        with rejected("invalid_store"):
            workspace.start(request_id="restore-v", link_kind="continuation",
                            link_checkpoint_id=checkpoint_id, origin_run_id=run_id)
        assert _query(workspace.directory, "SELECT request_id FROM requests WHERE request_id LIKE '%-v'") == []
        assert _query(workspace.directory, "SELECT id FROM runs") == [(run_id,)]
    finally:
        path.write_bytes(original)
    assert workspace.store.read(record="checkpoint", checkpoint_id=checkpoint_id, request_id="read-v").blobs == {
        digest: original,
    }


def test_unknown_symbols_survive_reads_but_cannot_be_classified(workspace):
    run_id = workspace.start()
    workspace.wait(run_id)
    with Database(workspace.directory).transaction(write=True) as db:
        db.execute("UPDATE runs SET state = 'future_run' WHERE id = ?", (run_id,))
        db.execute("INSERT INTO stages (run_id, kind, state) VALUES (?, 'future_stage', 'future_state')", (run_id,))
    assert workspace.reader.read(record="run", run_id=run_id).payload["state"] == "future_run"
    assert workspace.reader.status(run_id=run_id).payload["stages"] == [
        {"kind": "train", "state": "succeeded"}, {"kind": "future_stage", "state": "future_state"},
    ]
    for store in (workspace.reader, workspace.store):
        with rejected("invalid_request"):
            store.wait(run_id=run_id, timeout=0, request_id="unknown-wait")
    with rejected("invalid_request"):
        workspace.store.stop(run_id=run_id, request_id="unknown-stop")
    assert _query(workspace.directory, "SELECT request_id FROM requests WHERE request_id LIKE 'unknown-%'") == []
