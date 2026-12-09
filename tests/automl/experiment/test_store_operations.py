import fcntl
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from automl.experiment import Error, Store
from automl.experiment.database import Database
from automl.experiment.db_result import allocate_ids
from automl.experiment.lifecycle import launch_workspace, liveness_identity, open_workspace
from automl.experiment.manager import shutdown
from automl.experiment.measurement import checkpoint_input
from automl.experiment.operations import (
    normalize_delete,
    normalize_judge,
    normalize_run,
    normalize_wait,
)
from automl.experiment.values import json_text
from automl.paths import store_work_directory


_TIME = "2026-12-03T00:00:00Z"


@pytest.fixture
def database():
    parent = Path("data/mock/store")
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="store-operations-") as directory:
        database = Database(Path(directory) / "store")
        try:
            yield database
        finally:
            shutdown(database.root)
            rmtree(store_work_directory(database.root), ignore_errors=True)


@pytest.fixture
def store(database):
    return Store(database.root)


def _run(database, db, *, state="succeeded", plan="train", origin=None, link=None, checkpoint=None,
         evaluation_input=None):
    source = database.put_blob(db, b"source")
    launch_id = uuid4().hex
    start_request_id = f"start-{launch_id}"
    arguments = {"evaluation_input": evaluation_input, "prediction": None, "external_corpora": []}
    db.execute(
        "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, 'start', ?, '{}')",
        (start_request_id, json_text(arguments)),
    )
    run_id = allocate_ids(db, "runs")
    db.execute(
        """INSERT INTO runs (id, plan, state, accepted_at, finished_at, source_digest,
                             origin_run_id, link_kind, link_checkpoint_id, launch_id, start_request_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, plan, state, _TIME, _TIME if state == "succeeded" else None,
         source, origin, link, checkpoint, launch_id, start_request_id),
    )
    db.execute("UPDATE requests SET result = ? WHERE request_id = ?", (json_text({"run_id": run_id}), start_request_id))
    return run_id


def _checkpoint(database, db, run_id, ordinal=1):
    digest = database.put_blob(db, b"state")
    checkpoint_id = allocate_ids(db, "checkpoints")
    db.execute(
        """INSERT INTO checkpoints (id, run_id, ordinal, original_state_digest, state_digest)
           VALUES (?, ?, ?, ?, ?)""",
        (checkpoint_id, run_id, ordinal, digest, digest),
    )
    return checkpoint_id, digest


def _receipt(db, request_id):
    return db.execute("SELECT * FROM requests WHERE request_id = ?", (request_id,)).fetchone()


@pytest.mark.parametrize(("normalize", "arguments"), [
    (normalize_run, {}),
    (normalize_run, {"run_id": True}),
    (normalize_run, {"run_id": 0}),
    (normalize_run, {"run_id": 2**63}),
    (normalize_run, {"run_id": 1.0}),
    (normalize_run, {"run_id": 1, "plan": "train"}),
    (normalize_wait, {"run_id": 1, "timeout": False}),
    (normalize_wait, {"run_id": 1, "timeout": -1}),
    (normalize_wait, {"run_id": 1, "timeout": float("nan")}),
    (normalize_wait, {"run_id": 1, "timeout": float("inf")}),
    (normalize_wait, {"run_id": 1, "timeout": "1"}),
    (normalize_delete, {"checkpoint_id": None}),
    (normalize_judge, {}),
    (normalize_judge, {"body": 2}),
    (normalize_judge, {"body": "\ud800"}),
    (normalize_judge, {"body": "note", "corrects_id": False}),
    (normalize_judge, {"body": "note", "evidence": None}),
    (normalize_judge, {"body": "note", "evidence": [{"kind": "unknown", "target_id": 1}]}),
    (normalize_judge, {"body": "note", "evidence": [{"kind": "run"}]}),
    (normalize_judge, {"body": "note", "evidence": [{"kind": "run", "target_id": "1"}]}),
    (normalize_judge, {
        "body": "note",
        "evidence": [{"kind": "run", "target_id": 1}, {"kind": "run", "target_id": 1}],
    }),
])
def test_invalid_arguments_use_contract_error(normalize, arguments):
    with pytest.raises(Error) as rejected:
        normalize(**arguments)
    assert rejected.value.code == "invalid_request"


def test_wait_arguments_preserve_numeric_type_and_supply_null():
    assert normalize_wait(run_id=1) == {"run_id": 1, "timeout": None}
    assert type(normalize_wait(run_id=1, timeout=0)["timeout"]) is int
    assert type(normalize_wait(run_id=1, timeout=0.0)["timeout"]) is float


def test_judgment_defaults_first_write_and_no_store_from_rejection(database, store):
    with pytest.raises(Error) as missing:
        store.judge(request_id="judgment", body="note", corrects_id=1)
    assert missing.value.code == "not_found"
    assert not database.path.exists()
    judgment = store.judge(request_id="judgment", body="").payload
    with database.transaction() as db:
        receipt = _receipt(db, "judgment")
        assert db.execute("SELECT body FROM judgments").fetchone()[0] == ""
    assert receipt["arguments"] == '{"body":"","corrects_id":null,"evidence":[]}'
    assert receipt["result"] == json_text(judgment)


def test_judgment_retains_body_and_earlier_judgment(database, store):
    with database.transaction(write=True, create=True) as db:
        run_id = _run(database, db)
        checkpoint_id, _ = _checkpoint(database, db, run_id)
        evaluation_id = allocate_ids(db, "evaluations")
        db.execute(
            """INSERT INTO evaluations (id, run_id, ordinal, input_kind, input_checkpoint_id)
               VALUES (?, ?, 1, 'checkpoint', ?)""",
            (evaluation_id, run_id, checkpoint_id),
        )
    body = "  観測した結果\n次の行。  "
    evidence = [
        {"kind": "run", "target_id": run_id},
        {"kind": "evaluation", "target_id": evaluation_id},
        {"kind": "checkpoint", "target_id": checkpoint_id},
    ]
    original = store.judge(request_id="original", body=body, evidence=evidence).payload
    replay = store.judge(request_id="original", body=body, evidence=evidence[::-1]).payload
    assert replay == original
    original_id = original["judgment_id"]
    correction = store.judge(request_id="correct", body="訂正", corrects_id=original_id).payload
    assert correction["judgment_id"] > original_id
    reader = Store(database.root, read_only=True)
    first, second = reader.read(record="judgments").payload["judgments"]
    assert first == {**original, "request_id": "original", "body": body, "corrects_id": None}
    assert second["corrects_id"] == original_id
    record = reader.read(record="judgment", judgment_id=original_id).payload
    assert [
        (item["kind"], item["target_id"]) for item in record["judgment_evidence"]
    ] == [("checkpoint", checkpoint_id), ("evaluation", evaluation_id), ("run", run_id)]
    with pytest.raises(Error) as conflict:
        store.judge(request_id="original", body="different", evidence=evidence)
    assert conflict.value.code == "request_conflict"


@pytest.mark.parametrize("kind", ["run", "evaluation", "checkpoint"])
def test_judgment_missing_evidence_rolls_back(database, store, kind):
    store.judge(request_id="existing", body="before")
    with pytest.raises(Error) as rejected:
        store.judge(request_id="reusable", body="note", evidence=[{"kind": kind, "target_id": 99}])
    assert rejected.value.code == "not_found"
    with database.transaction() as db:
        assert _receipt(db, "reusable") is None
        assert db.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 1
    assert store.judge(request_id="reusable", body="without missing evidence").payload == {"judgment_id": 2}


def test_stop_retains_first_request_and_accepts_terminal_runs(database, store):
    with database.transaction(write=True, create=True) as db:
        active = _run(database, db, state="accepted")
        terminal = _run(database, db)
    assert store.stop(request_id="first", run_id=active).payload == {"run_id": active}
    assert store.stop(request_id="first", run_id=active).payload == {"run_id": active}
    assert store.stop(request_id="second", run_id=active).payload == {"run_id": active}
    assert store.stop(request_id="finished", run_id=terminal).payload == {"run_id": terminal}
    reader = Store(database.root, read_only=True)
    assert reader.status(run_id=active).payload["stop_request_id"] == "first"
    assert reader.status(run_id=terminal).payload["stop_request_id"] is None
    assert reader.status(run_id=terminal).payload["state"] == "succeeded"
    with database.transaction() as db:
        assert {row[0] for row in db.execute("SELECT request_id FROM requests WHERE operation = 'stop'")} == {
            "first", "second", "finished",
        }
    with pytest.raises(Error) as missing:
        store.stop(request_id="missing", run_id=terminal + 1)
    assert missing.value.code == "not_found"
    with database.transaction() as db:
        assert _receipt(db, "missing") is None


def test_status_reads_unknown_states_and_distinguishes_null_and_absent_reasons(database, store):
    with database.transaction(write=True, create=True) as db:
        run_id = _run(database, db, state="future")
        db.executemany(
            "INSERT INTO stages (run_id, kind, state, reason) VALUES (?, ?, ?, ?)",
            [(run_id, "abc", "future", "null"), (run_id, "xyz", "future", '"text"'),
             (run_id, "evaluate", "failed", '"failed evaluation"'), (run_id, "train", "succeeded", None)],
        )
    status = store.status(request_id="status", run_id=run_id).payload
    assert status == {
        "run_id": run_id,
        "state": "future",
        "finished_at": None,
        "stop_request_id": None,
        "stages": [
            {"kind": "train", "state": "succeeded"},
            {"kind": "evaluate", "state": "failed", "reason": "failed evaluation"},
            {"kind": "abc", "state": "future", "reason": None},
            {"kind": "xyz", "state": "future", "reason": "text"},
        ],
    }
    for operation in (store.wait, store.stop):
        with pytest.raises(Error) as rejected:
            operation(request_id="unknown", run_id=run_id)
        assert rejected.value.code == "invalid_request"
    with database.transaction() as db:
        assert _receipt(db, "unknown") is None
        assert db.execute("SELECT state, stop_request_id FROM runs").fetchone()[:] == ("future", None)


def _protect(database, db, method, owner, checkpoint_id):
    if method == "continuation":
        return _run(database, db, state="accepted", origin=owner, link=method, checkpoint=checkpoint_id)
    if method == "initialization":
        run_id = _run(database, db, state="accepted", link=method)
        db.execute(
            "INSERT INTO components (run_id, name, role, class_name, settings) "
            "VALUES (?, 'model', 'model', 'parts.Model', '{}')",
            (run_id,),
        )
        db.execute(
            "INSERT INTO initialization_inputs (run_id, component_name, checkpoint_id) VALUES (?, 'model', ?)",
            (run_id, checkpoint_id),
        )
        return run_id

    if method == "accepted evaluation":
        run_id = _run(database, db, state="accepted", plan="evaluate",
                      evaluation_input=checkpoint_input(checkpoint_id))
        db.execute(
            "INSERT INTO stages (run_id, kind, state) VALUES (?, 'evaluate', 'pending')",
            (run_id,),
        )
        return run_id

    # A completed evaluation still protects its input until its child exits.
    run_id = _run(database, db, state="running", plan="train_then_evaluate")
    db.execute(
        """INSERT INTO stages (run_id, kind, state, input_kind, input_checkpoint_id)
           VALUES (?, 'evaluate', 'succeeded', 'checkpoint', ?)""",
        (run_id, checkpoint_id),
    )
    return run_id


@pytest.mark.parametrize("method", ["continuation", "initialization", "accepted evaluation", "selected evaluation"])
def test_checkpoint_deletion_protects_input_until_consumer_finishes(database, store, method):
    with database.transaction(write=True, create=True) as db:
        owner = _run(database, db)
        checkpoint_id, digest = _checkpoint(database, db, owner)
        consumer = _protect(database, db, method, owner, checkpoint_id)
    with pytest.raises(Error) as protected:
        store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id)
    assert protected.value.code == "invalid_request"
    with database.transaction(write=True) as db:
        assert _receipt(db, "remove") is None
        assert db.execute("SELECT state_digest FROM checkpoints").fetchone()[0] == digest
        db.execute("UPDATE runs SET state = 'succeeded', finished_at = ? WHERE id = ?", (_TIME, consumer))
    assert store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id).payload == {
        "checkpoint_id": checkpoint_id,
    }


def test_unknown_consumer_state_keeps_checkpoint_protected(database, store):
    with database.transaction(write=True, create=True) as db:
        owner = _run(database, db)
        checkpoint_id, digest = _checkpoint(database, db, owner)
        _run(database, db, state="future", origin=owner, link="continuation", checkpoint=checkpoint_id)
    with pytest.raises(Error) as protected:
        store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id)
    assert protected.value.code == "invalid_request"
    with database.transaction() as db:
        assert _receipt(db, "remove") is None
        assert db.execute("SELECT state_digest FROM checkpoints").fetchone()[0] == digest


def test_checkpoint_protection_waits_for_consumer_liveness_lock(database, store):
    with database.transaction(write=True, create=True) as db:
        owner = _run(database, db)
        checkpoint_id, _ = _checkpoint(database, db, owner)
        consumer = _protect(database, db, "continuation", owner, checkpoint_id)
        db.execute("INSERT INTO stages (run_id, kind, state) VALUES (?, 'train', 'pending')", (consumer,))
        launch_id = db.execute("SELECT launch_id FROM runs WHERE id = ?", (consumer,)).fetchone()[0]

    workspace = launch_workspace(database.root, consumer, launch_id)
    workspace.mkdir(parents=True)
    reader = Store(database.root, read_only=True)
    with open_workspace(workspace) as directory_fd, (workspace / "writer.json").open("x+b") as liveness:
        fcntl.flock(liveness, fcntl.LOCK_EX)
        identity = liveness_identity(database.root, consumer, launch_id, directory_fd, liveness)
        liveness.write(json_text({**identity, "pid": 123}).encode("ascii"))
        liveness.flush()
        with pytest.raises(Error) as protected:
            store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id)
        assert protected.value.code == "invalid_request"
        assert reader.status(run_id=consumer).payload["state"] == "accepted"

    assert reader.status(run_id=consumer).payload["state"] == "accepted"
    store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id)
    status = reader.status(run_id=consumer).payload
    assert status["state"] == "interrupted"
    assert status["stages"] == [{"kind": "train", "state": "skipped"}]


def test_checkpoint_deletion_preserves_fact_and_shared_blob_until_last_reference(database, store):
    with database.transaction(write=True, create=True) as db:
        run_id = _run(database, db)
        first, digest = _checkpoint(database, db, run_id)
        second, _ = _checkpoint(database, db, run_id, ordinal=2)
    read = {"record": "checkpoint", "checkpoint_id": first}
    retained = store.read(request_id="read", **read)
    assert retained.blobs == {digest: b"state"}

    assert store.delete_checkpoint_state(request_id="delete", checkpoint_id=first).payload == {
        "checkpoint_id": first,
    }
    replay = store.read(request_id="read", **read)
    assert replay.payload == retained.payload
    assert replay.blobs == retained.blobs
    deleted = store.read(request_id="after-delete", **read)
    assert deleted.payload == {**retained.payload, "state_digest": None}
    assert deleted.blobs == {}

    store.delete_checkpoint_state(request_id="delete-second", checkpoint_id=second)
    assert not (database.root / "blobs" / digest).exists()
    replay = store.read(request_id="read", **read)
    assert replay.payload == retained.payload
    assert replay.blobs == {digest: None}
    assert store.delete_checkpoint_state(request_id="delete", checkpoint_id=first).payload == {
        "checkpoint_id": first,
    }
    assert store.delete_checkpoint_state(request_id="new-delete", checkpoint_id=first).payload == {
        "checkpoint_id": first,
    }
    with pytest.raises(Error) as missing:
        store.delete_checkpoint_state(request_id="missing", checkpoint_id=second + 1)
    assert missing.value.code == "not_found"
    with database.transaction() as db:
        assert _receipt(db, "missing") is None
        assert db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 2


@pytest.mark.parametrize("missing", [False, True])
def test_checkpoint_deletion_rejects_invalid_retained_blob(database, store, missing):
    with database.transaction(write=True, create=True) as db:
        run_id = _run(database, db)
        checkpoint_id, digest = _checkpoint(database, db, run_id)
    path = database.root / "blobs" / digest
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"damaged")
    with pytest.raises(Error) as rejected:
        store.delete_checkpoint_state(request_id="delete", checkpoint_id=checkpoint_id)
    assert rejected.value.code == "invalid_store"
    with database.transaction() as db:
        assert _receipt(db, "delete") is None
        assert db.execute("SELECT state_digest FROM checkpoints").fetchone()[0] == digest
