"""Public request identity is shared across operations and writable clients."""

import os
import shutil
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Error, Store
from automl.experiment.database import Database
from automl.experiment.manager import Connection, UnavailableError, _OWNER_LOCK, _lock, shutdown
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
            shutdown(path)
            shutil.rmtree(store_work_directory(path), ignore_errors=True)


def test_concurrent_first_request_publishes_one_result(store_dir):
    def create(_):
        return Store(store_dir).judge(request_id="decision", body="本文").payload

    with ThreadPoolExecutor(6) as callers:
        assert list(callers.map(create, range(6))) == [{"judgment_id": 1}] * 6
    with Database(store_dir, read_only=True).transaction() as db:
        for table in ("requests", "judgments", "project"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1
        assert db.execute(
            "SELECT judgments.id FROM judgments JOIN requests USING (request_id) WHERE requests.operation = 'judge'"
        ).fetchone()[0] == 1


def test_text_subclasses_use_the_same_receipt_as_plain_strings(store_dir):
    class Request(StrEnum):
        REVIEW = "review"

    class Text(str):
        def __str__(self):
            return "displayed text"

    store = Store(store_dir)
    first = store.judge(request_id=Request.REVIEW, body=Text("本文"))
    assert first.payload == {"judgment_id": 1}
    assert store.judge(request_id="review", body="本文") == first
    judgment = store.read(record="judgment", judgment_id=1).payload
    assert judgment["request_id"] == "review"
    assert judgment["body"] == "本文"


@pytest.mark.parametrize("committed", [False, True], ids=["before-commit", "lost-commit-reply"])
def test_judgment_receipt_after_manager_interruption(store_dir, monkeypatch, committed):
    store = Store(store_dir)
    assert store.judge(request_id="first", body="Create the store").payload == {"judgment_id": 1}
    call = Connection._call
    injected = False

    def interrupt(connection, command, *args):
        nonlocal injected
        if command != "commit" or injected:
            return call(connection, command, *args)
        injected = True
        if committed:
            call(connection, command, *args)
        os.kill(connection.manager_pid, signal.SIGKILL)
        with _lock(store_dir, _OWNER_LOCK, exclusive=True, deadline=time.monotonic() + 10):
            pass
        if committed:
            # The COMMIT completed, but the caller cannot use its response.
            raise UnavailableError("The commit reply was lost.")
        return call(connection, command, *args)

    with monkeypatch.context() as fault:
        fault.setattr(Connection, "_call", interrupt)
        with pytest.raises(Error) as caught:
            store.judge(request_id="uncertain", body="One durable judgment")
    assert injected
    if committed:
        assert caught.value.code == "durability_error"
        assert caught.value.acceptance == "accepted"
        assert caught.value.result == {"judgment_id": 2}
        with pytest.raises(Error) as conflict:
            store.judge(request_id="uncertain", body="A different request")
        assert conflict.value.code == "request_conflict"
    else:
        assert caught.value.acceptance == "rejected"

    reader = Store(store_dir, read_only=True)
    before = reader.read(record="judgments").payload["judgments"]
    assert [row["request_id"] for row in before] == (["first", "uncertain"] if committed else ["first"])
    body = "One durable judgment" if committed else "A corrected request"
    for _ in range(2):
        assert store.judge(request_id="uncertain", body=body).payload == {"judgment_id": 2}
    assert [row["body"] for row in reader.read(record="judgments").payload["judgments"]] == [
        "Create the store", body,
    ]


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
    with Database(store_dir, read_only=True).transaction() as db:
        assert [row["request_id"] for row in db.execute("SELECT request_id FROM requests")] == ["r"]


@pytest.mark.parametrize("corrupt", ["null", "{oops", '{"key":1,"key":2}'])
def test_replay_rejects_corrupt_stored_result(store_dir, corrupt):
    store = Store(store_dir)
    store.judge(request_id="r", body="ok")
    with Database(store_dir).transaction(write=True) as db:
        db.execute("UPDATE requests SET result = ?", (corrupt,))
    with pytest.raises(Error) as broken:
        store.judge(request_id="r", body="ok")
    assert broken.value.code == "invalid_store"
