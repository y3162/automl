import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Error, Store, migration
from automl.experiment.administration import normalize_protect_checkpoints
from automl.experiment.database import Database
from automl.experiment.facts import record_usage
from automl.experiment.operations import normalize_judge
from automl.experiment.values import json_text
from automl.paths import STORE_STAGING_PREFIX, store_path_digest, store_work_directory


_JUDGMENT = "確認済み\n空白と文字列をそのまま保存  "
_PROJECT = "legacy-project"
_ACCEPTED_AT = "2026-04-01T00:00:00Z"
_FINISHED_AT = "2026-04-01T00:00:01Z"
_SOURCE = b"source archive bytes"
_STATE = b"retained checkpoint"
_PENDING = b"released state pending collection"
_MISSING = b"released state already collected"
_VERSION = "v1"
_SAMPLE = "試料\0a"


def _digest(data):
    return sha256(data).hexdigest()


@pytest.fixture
def paths():
    mock = Path(__file__).resolve().parents[3] / "data/mock/store"
    mock.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=mock, prefix="sqlite-migration-") as directory:
        source, destination = Path(directory) / "before", Path(directory) / "after"
        try:
            yield source, destination
        finally:
            work = store_work_directory(destination)
            if work.exists():
                shutil.rmtree(work)


def _receipt(db, request_id, operation, arguments, response):
    db.execute(
        "INSERT INTO requests VALUES (?, ?, ?, ?)",
        (request_id, operation, json_text(arguments), json_text(response)),
    )


def _seed(source, *, version=2):
    source.mkdir()
    blobs = source / "blobs"
    blobs.mkdir()
    for data in (_SOURCE, _STATE, _PENDING):
        (blobs / _digest(data)).write_bytes(data)
    path = source / "store.sqlite"
    admin = None
    with closing(sqlite3.connect(path)) as db, db:
        schema = Path(migration.__file__).with_name("schema.sql")
        db.executescript(schema.read_text(encoding="utf-8"))
        if version == 3:
            db.executescript(schema.with_name("run_control_schema.sql").read_text(encoding="utf-8"))
            db.execute("PRAGMA user_version = 3")
        db.execute("INSERT INTO project VALUES (1, ?)", (_PROJECT,))
        _receipt(db, "start", "start", {"external_corpora": []}, {"run_id": 7})
        db.execute(
            """INSERT INTO runs
               (id, launch_id, start_request_id, plan, state, accepted_at, finished_at, source_digest)
               VALUES (7, ?, 'start', 'train', 'interrupted', ?, ?, ?)""",
            ("1" * 32, _ACCEPTED_AT, _FINISHED_AT, _digest(_SOURCE)),
        )
        db.execute("INSERT INTO stages (run_id, kind, state) VALUES (7, 'train', 'interrupted')")
        db.execute("INSERT INTO components VALUES (7, 'data', 'data', 'fixtures.Data', '{}')")
        db.execute("INSERT INTO versions VALUES (3, ?, 7, 'data', 'bytes', NULL, NULL)", (_VERSION,))
        db.execute(
            """INSERT INTO version_inputs (version_id, ordinal, kind, corpus_id, corpus_digest)
               VALUES (?, 1, 'corpus', 'external', ?)""",
            (_VERSION, _digest(b"external")),
        )
        db.executemany(
            "INSERT INTO samples VALUES (?, ?, ?, 'train', ?)",
            [(3, _VERSION, _SAMPLE, _digest(_STATE)), (4, _VERSION, "試料\0b", None)],
        )
        db.execute("INSERT INTO sample_inputs VALUES (7, ?, ?, 1, '外部入力')", (_VERSION, _SAMPLE))
        db.executemany(
            "INSERT INTO usages VALUES (?, 7, ?, ?, ?, ?, ?)",
            [(ordinal, process, position, _VERSION, _SAMPLE, '{"signed_zero":-0.0}')
             for ordinal, process, position in ((3, 2, 1), (10, 0, 1), (11, 2, 2), (15, 0, 2))],
        )
        db.executemany(
            "INSERT INTO checkpoints VALUES (?, 7, ?, ?, ?, NULL)",
            [
                (20, 1, _digest(_STATE), _digest(_STATE)),
                (24, 2, _digest(_PENDING), None),
                (26, 3, _digest(_MISSING), None),
            ],
        )
        db.executemany("INSERT INTO checkpoint_extents VALUES (20, ?, ?)", [(0, 1), (2, 2)])
        db.executemany("INSERT INTO blob_collection_queue VALUES (?)", [(_digest(_PENDING),), (_digest(_MISSING),)])
        _receipt(db, "confirmed", "judge", normalize_judge(body=_JUDGMENT), {"judgment_id": 5})
        db.execute("INSERT INTO judgments VALUES (5, ?, NULL, 'confirmed')", (_JUDGMENT,))
        db.execute("UPDATE sqlite_sequence SET seq = 12 WHERE name = 'judgments'")
        if version == 3:
            _receipt(db, "continuation", "start", {"external_corpora": []}, {"run_id": 9})
            db.execute(
                """INSERT INTO runs
                   (id, launch_id, start_request_id, plan, state, accepted_at, finished_at, origin_run_id,
                    link_kind, link_checkpoint_id, source_digest)
                   VALUES (9, ?, 'continuation', 'train', 'interrupted', ?, ?, 7, 'continuation', 20, ?)""",
                ("2" * 32, _ACCEPTED_AT, _FINISHED_AT, _digest(_SOURCE)),
            )
            stat = path.stat()
            identity = _digest(json_text([_PROJECT, store_path_digest(source), stat.st_dev, stat.st_ino]).encode())
            target = {"run_id": 9, "launch_id": "2" * 32, "store_id": identity, "revision": "3" * 64}
            admin = normalize_protect_checkpoints(target=target, actor="operator", reason="archive", checkpoint_ids=[20])
            _receipt(db, "protect", "protect_checkpoints", admin, {"operation_id": 13})
            db.execute("INSERT INTO run_control_operations VALUES (13, 9, 'protect', 'protect_checkpoints')")
            db.execute("INSERT INTO checkpoint_protections VALUES (9, 20, 13)")
            db.execute("INSERT INTO continuation_reservations VALUES (9, 20, 13)")
            db.execute("UPDATE sqlite_sequence SET seq = 20 WHERE name = 'run_control_operations'")
    return admin


def _tree_contents(path):
    return {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()}


@pytest.mark.parametrize("version", [2, 3])
def test_copy_preserves_history_receipts_blobs_and_id_counters(paths, version):
    source, destination = paths
    old_admin = _seed(source, version=version)
    original = _tree_contents(source)

    report = migration.migrate_sqlite_store(source, destination)
    assert report["project_id"] == _PROJECT
    assert report["sqlite_schema_version"] == version
    assert report["row_counts"]["samples"] == 2
    assert report["row_counts"]["usages"] == 4
    assert report["row_counts"]["blob_collection_queue"] == 2
    assert report["retained_blob_count"] == 2
    assert report["retained_blob_bytes"] == len(_SOURCE) + len(_STATE)
    assert _tree_contents(source) == original
    assert {file.name for file in destination.iterdir()} == {"store.duckdb", "blobs"}
    assert sorted(file.name for file in (destination / "blobs").iterdir()) == sorted(
        [_digest(_SOURCE), _digest(_STATE)]
    )
    shutil.rmtree(store_work_directory(destination))
    source.rename(source.with_name("archived"))

    store = Store(destination)
    reader = Store(destination, read_only=True)
    try:
        assert store.judge(request_id="confirmed", body=_JUDGMENT).payload == {"judgment_id": 5}
        with pytest.raises(Error) as conflict:
            store.judge(request_id="confirmed", body=_JUDGMENT.strip())
        assert conflict.value.code == "request_conflict"
        assert store.judge(request_id="after-copy", body="追記").payload == {"judgment_id": 13}
        assert reader.read(record="sample", version_id=_VERSION, sample_id=_SAMPLE).blobs == {_digest(_STATE): _STATE}
        assert reader.read(record="sample", version_id=_VERSION, sample_id="試料\0b").blobs == {}
        page = reader.read(record="usages", run_id=7, after=3, through=14, limit=1).payload
        assert [(row["process"], row["position"]) for row in page["usages"]] == [(0, 1)]
        assert page["page"] == {"through": 11, "next_after": 10}
        extent = reader.read(record="checkpoint", checkpoint_id=20)
        assert extent.blobs == {_digest(_STATE): _STATE}
        assert [(row["process"], row["end_position"]) for row in extent.payload["checkpoint_extents"]] == [(0, 1), (2, 2)]

        if old_admin is not None:
            with pytest.raises(Error) as changed:
                store.protect_checkpoints(request_id="protect", **old_admin)
            assert changed.value.code == "target_changed"
            control = reader.read(record="run_control", run_id=9).payload
            assert control["schema_version"] == 3
            assert control["continuation"]["operator_request_id"] == "protect"
            assert control["target"]["store_id"] != old_admin["target"]["store_id"]
            history = reader.read(record="run_control_history", run_id=9).payload
            assert history["run_control_history"] == [{"operation_id": 13}]
            with pytest.raises(Error) as protected:
                store.delete_checkpoint_state(request_id="still-protected", checkpoint_id=20)
            assert protected.value.code == "invalid_request"
            released = store.release_protection(
                request_id="release", target=control["target"], actor="operator", reason="verified",
                checkpoint_ids=[20], release_continuation=True,
            )
            assert released.payload["operation_id"] == 21

        store.delete_checkpoint_state(request_id="collect", checkpoint_id=20)
        assert reader.read(record="checkpoint", checkpoint_id=20).blobs == {}
        assert reader.read(record="sample", version_id=_VERSION, sample_id=_SAMPLE).blobs == {_digest(_STATE): _STATE}
        database = Database(destination)
        with database.transaction(write=True) as db:
            assert db.execute("SELECT digest FROM blob_collection_queue").fetchall() == []
            record_usage(database, db, 7, 2, 3, _VERSION, _SAMPLE)
        next_use = reader.read(record="usages", run_id=7, process=2, after=2, limit=1).payload
        assert [row["position"] for row in next_use["usages"]] == [3]
        assert next_use["page"] == {"through": 3, "next_after": None}
    finally:
        Database(destination).quiesce()


@pytest.mark.parametrize(("change", "expected"), [
    ("PRAGMA user_version = 1", "unsupported_store"),
    ("CREATE TABLE unexpected (a TEXT)", "invalid_store"),
    ("UPDATE runs SET state = 'running'", "invalid_store"),
    ("UPDATE usages SET sample_id = 'missing'", "invalid_store"),
    ("PRAGMA journal_mode = WAL", "invalid_store"),
])
def test_incompatible_source_is_never_changed_or_published(paths, change, expected):
    source, destination = paths
    _seed(source)
    with closing(sqlite3.connect(source / "store.sqlite")) as db, db:
        db.execute(change).fetchall()
    original = _tree_contents(source)
    assert original.keys() == {
        Path("store.sqlite"), *(Path("blobs", _digest(data)) for data in (_SOURCE, _STATE, _PENDING))
    }
    with pytest.raises(Error) as rejected:
        migration.migrate_sqlite_store(source, destination)
    assert rejected.value.code == expected
    assert not destination.exists()
    assert _tree_contents(source) == original


def test_corrupt_retained_blob_prevents_publication_and_allows_retry(paths):
    source, destination = paths
    _seed(source)
    path = source / "blobs" / _digest(_STATE)
    path.write_bytes(b"corrupt")
    with pytest.raises(Error, match="SHA-256"):
        migration.migrate_sqlite_store(source, destination)
    assert not destination.exists()
    assert list(destination.parent.glob(f"{STORE_STAGING_PREFIX}*")) == []
    assert path.read_bytes() == b"corrupt"
    path.write_bytes(_STATE)
    assert migration.migrate_sqlite_store(source, destination)["retained_blob_count"] == 2


def test_open_sqlite_rollback_journal_is_preserved(paths):
    source, destination = paths
    _seed(source)
    with closing(sqlite3.connect(source / "store.sqlite")) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE runs SET state = 'running'")
        assert (source / "store.sqlite-journal").is_file()
        original = _tree_contents(source)
        with pytest.raises(Error, match="journal files"):
            migration.migrate_sqlite_store(source, destination)
        assert _tree_contents(source) == original
        assert not destination.exists()


def test_interrupted_conversion_leaves_source_reusable(paths):
    source, destination = paths
    _seed(source)
    original = _tree_contents(source)
    script = """
import os
import signal
import sys
from automl.experiment import migration

def stop_before_publication(*args):
    os.kill(os.getpid(), signal.SIGKILL)

migration._publish = stop_before_publication
migration.migrate_sqlite_store(*sys.argv[1:])
"""
    process = subprocess.run([sys.executable, "-c", script, str(source), str(destination)], timeout=30)
    assert process.returncode == -signal.SIGKILL
    assert not destination.exists()
    assert _tree_contents(source) == original
    assert migration.migrate_sqlite_store(source, destination)["row_counts"]["usages"] == 4


def test_concurrent_conversion_publishes_once(paths, monkeypatch):
    source, destination = paths
    _seed(source)
    publish = migration._publish
    ready = threading.Barrier(2)

    def publish_together(staged, destination):
        ready.wait(timeout=20)
        publish(staged, destination)

    def convert():
        try:
            return migration.migrate_sqlite_store(source, destination)["project_id"]
        except Error as error:
            return error.code

    monkeypatch.setattr(migration, "_publish", publish_together)
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert set(executor.map(lambda _: convert(), range(2))) == {_PROJECT, "invalid_request"}
    assert {file.name for file in destination.iterdir()} == {"store.duckdb", "blobs"}
    assert list(destination.parent.glob(f"{STORE_STAGING_PREFIX}*")) == []


def test_existing_destination_is_never_replaced(paths):
    source, destination = paths
    _seed(source)
    destination.symlink_to(destination.with_name("absent"), target_is_directory=True)
    with pytest.raises(Error) as rejected:
        migration.migrate_sqlite_store(source, destination)
    assert rejected.value.code == "invalid_request"
    assert destination.is_symlink()
    destination.unlink()
    destination.mkdir()
    with pytest.raises(Error) as rejected:
        migration.migrate_sqlite_store(source, destination)
    assert rejected.value.code == "invalid_request"
    assert list(destination.iterdir()) == []
    destination.rmdir()
    destination.write_bytes(b"existing file")
    with pytest.raises(Error) as rejected:
        migration.migrate_sqlite_store(source, destination)
    assert rejected.value.code == "invalid_request"
    assert destination.read_bytes() == b"existing file"
