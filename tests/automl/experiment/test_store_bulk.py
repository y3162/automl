"""Transfer large result sets and bulk writes through the detached owner."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Store, manager
from automl.experiment.database import Database, PublicationError
from automl.paths import store_work_directory


_INSERT = "INSERT INTO blob_collection_queue (digest) VALUES (?)"


@pytest.fixture
def database():
    root = Path(__file__).resolve().parents[3] / "data/mock/store"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix="store-bulk-") as directory:
        db = Database(Path(directory) / "store")
        try:
            Store(db.root).judge(request_id="create", body="Create the Store")
            yield db
        finally:
            manager.shutdown(db.root)
            shutil.rmtree(store_work_directory(db.root), ignore_errors=True)


def test_large_query_returns_ordered_batches_and_independent_cursors(database, monkeypatch):
    receive = manager._Channel.receive
    lengths = []

    def record_batch(channel):
        reply = receive(channel)
        if reply[0] == "rows":
            lengths.append(len(reply[1]))
        return reply

    monkeypatch.setattr(manager._Channel, "receive", record_batch)
    size = 2 * manager.ROWS_PER_BATCH + 3
    with database.transaction() as db:
        results = db.execute("SELECT i AS ordinal FROM range(?) AS t(i) ORDER BY i", (size,))
        assert results.fetchone()["ordinal"] == 0
        # A later operation on the same snapshot cannot replace a result cursor.
        assert db.execute("SELECT COUNT(*) FROM project").fetchone()[0] == 1
        assert [row["ordinal"] for row in results] == list(range(1, size))
        assert results.fetchone() is None
    assert lengths == [manager.ROWS_PER_BATCH, manager.ROWS_PER_BATCH]


def test_executemany_transfers_only_one_batch_at_a_time(database, monkeypatch):
    monkeypatch.setattr(manager, "ROWS_PER_BATCH", 4)
    request = manager.Connection._call
    lengths = []
    produced = []

    def record_batch(connection, command, *args):
        if command == "executemany":
            lengths.append(len(args[1]))
            assert sum(lengths) == len(produced)
        return request(connection, command, *args)

    def rows():
        for index in range(11):
            digest = f"{index:064x}"
            produced.append(digest)
            yield (digest,)

    monkeypatch.setattr(manager.Connection, "_call", record_batch)
    with database.transaction(write=True) as db:
        assert db.executemany(_INSERT, rows()).rowcount == 11
        with database.transaction() as observer:
            assert observer.execute("SELECT digest FROM blob_collection_queue").fetchall() == []
    with database.transaction() as db:
        actual = db.execute("SELECT digest FROM blob_collection_queue ORDER BY digest")
        assert [row["digest"] for row in actual] == produced
    assert lengths == [4, 4, 3]


@pytest.mark.parametrize("failure", ["iterator", "constraint"])
def test_bulk_write_failure_cannot_commit_earlier_batches(database, monkeypatch, failure):
    monkeypatch.setattr(manager, "ROWS_PER_BATCH", 2)

    def rows():
        yield ("1",)
        yield ("2",)
        if failure == "iterator":
            raise ValueError("Cannot produce the next row")
        yield ("1",)

    error = ValueError if failure == "iterator" else manager.IntegrityError
    with pytest.raises(PublicationError, match="must be rolled back"):
        with database.transaction(write=True) as db:
            with pytest.raises(error):
                db.executemany(_INSERT, rows())
    with database.transaction() as db:
        assert db.execute("SELECT digest FROM blob_collection_queue").fetchall() == []
