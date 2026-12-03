"""Public request identity is shared across operations and writable clients."""

import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest

from automl.experiment import Error, Store, operations
from automl.paths import store_work_directory


@pytest.fixture
def store_dir():
    # work_directory maps each of these stores to its own sibling work tree.
    parent = Path("data/mock/store")
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="request-identity-") as directory:
        path = Path(directory)
        try:
            yield path
        finally:
            shutil.rmtree(store_work_directory(path), ignore_errors=True)


def test_concurrent_first_request_publishes_one_result(store_dir):
    def create(_):
        return Store(store_dir).judge(request_id="decision", body="本文").payload

    with ThreadPoolExecutor(6) as callers:
        assert list(callers.map(create, range(6))) == [{"judgment_id": 1}] * 6
    dbpath = store_dir / "store.sqlite"
    with closing(sqlite3.connect(dbpath)) as db:
        for table in ("requests", "judgments", "project"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (1,)
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_receipt_conflicts_precede_classification_and_read_only_ignores_receipt(store_dir):
    store = Store(store_dir)
    first = store.judge(request_id="r", body="ok")
    for method, fields in [(store.judge, {"body": False}), (store.read, {"record": "unknown"}), (store.wait, {})]:
        with pytest.raises(Error) as conflict:
            method(request_id="r", **fields)
        assert conflict.value.code == "request_conflict"
    assert store.judge(request_id="r", body="ok", evidence=[], corrects_id=None) == first
    observer = Store(store_dir, read_only=True)
    assert observer.read(request_id="r", record="judgments") == observer.read(record="judgments")
    for method in (observer.judge, observer.start, observer.stop, observer.delete_checkpoint_state):
        with pytest.raises(Error) as denied:
            method(request_id="other")
        assert denied.value.code == "invalid_request"
    with closing(sqlite3.connect(store_dir / "store.sqlite")) as db:
        assert db.execute("SELECT request_id FROM requests").fetchall() == [("r",)]


@pytest.mark.parametrize("corrupt", ["null", "{oops", '{"key":1,"key":2}'])
def test_replay_rejects_corrupt_stored_result(store_dir, corrupt):
    store = Store(store_dir)
    store.judge(request_id="r", body="ok")
    with closing(sqlite3.connect(store_dir / "store.sqlite")) as db, db:
        db.execute("UPDATE requests SET result = ?", (corrupt,))
    with pytest.raises(Error) as broken:
        store.judge(request_id="r", body="ok")
    assert broken.value.code == "invalid_store"


def test_wait_timeout_uses_observation_before_delayed_receipt(store_dir, monkeypatch):
    store = Store(store_dir)
    store.judge(request_id="seed", body="initialize store")
    dbpath = store_dir / "store.sqlite"
    with closing(sqlite3.connect(dbpath)) as writer:
        writer.execute(
            "INSERT INTO runs (plan, state, accepted_at, source_digest) VALUES (?, ?, ?, ?)",
            ("train", "accepted", "2026-12-03T00:00:00Z", "0" * 64),
        )
        writer.execute("INSERT INTO stages (run_id, kind, state) VALUES (1, 'train', 'pending')")
        writer.commit()
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE runs SET state = 'running' WHERE id = 1")
        observed = Event()
        read_status = operations.status_payload

        def observe(conn, run_id):
            snapshot = read_status(conn, run_id)
            observed.set()
            return snapshot

        monkeypatch.setattr(operations, "status_payload", observe)
        with ThreadPoolExecutor(1) as callers:
            reply = callers.submit(store.wait, request_id="poll", run_id=1, timeout=0)
            try:
                assert observed.wait(5)
            finally:
                writer.commit()
            assert reply.result(timeout=5).payload["state"] == "accepted"
    assert store.wait(request_id="poll", run_id=1, timeout=0).payload["state"] == "accepted"
    assert Store(store_dir, read_only=True).wait(run_id=1, timeout=0).payload["state"] == "running"
