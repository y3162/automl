import shutil
import sqlite3
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from threading import Event

import pytest

from automl.experiment.database import Database
from automl.experiment.values import Error, integer, json_text, parse_json, stored_json
from automl.paths import store_work_directory


@pytest.fixture
def database():
    parent = Path(__file__).resolve().parents[3] / "data/mock/store"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="sqlite-contract-") as directory:
        db = Database(Path(directory) / "history")
        try:
            yield db
        finally:
            shutil.rmtree(store_work_directory(db.root), ignore_errors=True)


def _judgment(db, key):
    db.execute(
        "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, 'judge', '{}', '{}')",
        (key,),
    )
    return db.execute(
        "INSERT INTO judgments (body, request_id) VALUES ('test', ?)", (key,)
    ).lastrowid


def _checkpoint(database, *, shared_by=None):
    with database.transaction(write=True, create=True) as db:
        state = database.put_blob(db, b"checkpoint state")
        source = state if shared_by == "source" else database.put_blob(db, b"project source")
        db.execute(
            "INSERT INTO requests (request_id, operation, arguments, result) VALUES ('start', 'start', ?, '{}')",
            (json_text({"external_corpora": [], "evaluation_input": None, "prediction": None}),),
        )
        run = db.execute(
            "INSERT INTO runs (launch_id, start_request_id, plan, state, accepted_at, source_digest) "
            "VALUES (?, 'start', 'train', 'succeeded', '2026-12-03T00:00:00Z', ?)",
            ("1" * 32, source),
        ).lastrowid
        db.execute("UPDATE requests SET result = ? WHERE request_id = 'start'", (json_text({"run_id": run}),))
        checkpoint = db.execute(
            "INSERT INTO checkpoints (run_id, ordinal, original_state_digest, state_digest) "
            "VALUES (?, 0, ?, ?)",
            (run, state, state),
        ).lastrowid
        if shared_by == "log":
            db.execute("INSERT INTO logs (run_id, name, digest) VALUES (?, 'example', ?)", (run, state))
        if shared_by == "sample":
            db.execute(
                "INSERT INTO components (run_id, name, role, class_name, settings) "
                "VALUES (?, 'data', 'data', 'data.Component', '{}')",
                (run,),
            )
            db.execute(
                "INSERT INTO versions (version_id, run_id, component_name, kind) VALUES ('v', ?, 'data', 'bytes')",
                (run,),
            )
            db.execute(
                "INSERT INTO samples (version_id, sample_id, split, digest) VALUES ('v', 's', 'test', ?)",
                (state,),
            )
        if shared_by == "evaluation_blob":
            evaluation = db.execute(
                "INSERT INTO evaluations (run_id, ordinal, input_kind, input_checkpoint_id) "
                "VALUES (?, 0, 'checkpoint', ?)",
                (run, checkpoint),
            ).lastrowid
            db.execute("INSERT INTO stages (run_id, kind, state) VALUES (?, 'train', 'succeeded')", (run,))
            db.execute(
                "INSERT INTO components VALUES (?, 'validation', 'evaluator', 'fixture.Evaluator', '{}')", (run,),
            )
            call = db.execute(
                """INSERT INTO evaluation_calls (run_id, stage, component_name, started_at, outcome)
                   VALUES (?, 'train', 'validation', '2026-12-03T00:00:01Z', 'unconfirmed')""",
                (run,),
            ).lastrowid
            db.execute(
                """INSERT INTO evaluation_blobs (evaluation_id, name, digest, evaluation_call_id)
                   VALUES (?, 'output', ?, ?)""",
                (evaluation, state, call),
            )
        db.execute(
            "INSERT INTO requests (request_id, operation, arguments, result) VALUES ('read', 'read', '{}', ?)",
            (json_text({"state_digest": state}),),
        )
    return run, checkpoint, state


def _drop_state(database, checkpoint):
    with database.transaction(write=True) as db:
        db.execute("UPDATE checkpoints SET state_digest = NULL WHERE id = ?", (checkpoint,))


@pytest.mark.parametrize("read_only", [False, True])
def test_opening_missing_store_creates_no_files(database, read_only):
    with pytest.raises(Error) as refusal:
        with Database(database.root, read_only=read_only).transaction():
            pytest.fail("Opened a nonexistent store.")
    assert refusal.value.code == "not_found"
    assert not database.root.exists()
    assert not store_work_directory(database.root).exists()


def test_first_refusal_rolls_back_schema_receipt_and_blobs(database):
    with pytest.raises(Error, match="Rejected before acceptance"):
        with database.transaction(write=True, create=True) as db:
            assert _judgment(db, "reuse") == 1
            digest = database.put_blob(db, b"unaccepted")
            assert database.read_blob(digest, db=db) == b"unaccepted"
            assert not database.path.exists()
            raise Error("invalid_request", "Rejected before acceptance.")

    assert not database.root.exists()
    with database.transaction(write=True, create=True) as db:
        assert _judgment(db, "reuse") == 1
    assert set(database.root.iterdir()) == {database.path, database.blobs}
    assert not list(database.blobs.iterdir())


def test_orphaned_journal_cannot_be_attached_to_a_new_project(database):
    database.root.mkdir()
    journal = database.path.with_name("store.sqlite-journal")
    journal.write_bytes(b"orphaned journal")
    with pytest.raises(Error) as refusal:
        with database.transaction(write=True, create=True):
            pytest.fail("Created a store over somebody else's journal.")
    assert refusal.value.code == "invalid_store"
    assert not database.path.exists()
    assert journal.read_bytes() == b"orphaned journal"


def test_first_requests_serialize_on_one_project_identity(database):
    second_started = Event()
    second_entered = Event()

    def second():
        second_started.set()
        with database.transaction(write=True, create=True) as db:
            second_entered.set()
            return db.execute("SELECT project_id FROM project").fetchone()[0], _judgment(db, "second")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with database.transaction(write=True, create=True) as db:
            project = db.execute("SELECT project_id FROM project").fetchone()[0]
            assert _judgment(db, "first") == 1
            pending = pool.submit(second)
            assert second_started.wait(5)
            assert not second_entered.is_set()
            with pytest.raises(Error) as refusal:
                with Database(database.root, read_only=True).transaction():
                    pytest.fail("Read an unaccepted project.")
            assert refusal.value.code == "not_found"
        assert pending.result(5) == (project, 2)


def test_installed_schema_matches_the_documented_contract(database):
    specification = Path(__file__).resolve().parents[3] / "docs/30_detailed_design/11_store_schema.md"
    ddl = specification.read_text(encoding="utf-8").split("```sql\n")[1].split("```")[0]

    def schema(connection):
        rows = connection.execute("SELECT name, type, sql FROM sqlite_schema ORDER BY name")
        return [(name, kind, " ".join(sql.split()) if sql else None) for name, kind, sql in rows]

    with closing(sqlite3.connect(":memory:")) as expected:
        expected.executescript(ddl)
        with database.transaction(write=True, create=True) as actual:
            assert schema(actual) == schema(expected)
            for setting in ("application_id", "user_version", "encoding", "foreign_keys"):
                assert actual.execute(f"PRAGMA {setting}").fetchone()[0] == expected.execute(
                    f"PRAGMA {setting}"
                ).fetchone()[0]


def test_sqlite_schema_constraints_and_copy(database):
    _, checkpoint, digest = _checkpoint(database)
    with database.transaction() as db:
        assert db.execute("PRAGMA application_id").fetchone()[0] == 1095584817
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert db.execute("PRAGMA encoding").fetchone()[0] == "UTF-8"
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        project = db.execute("SELECT project_id FROM project").fetchone()[0]
        objects = db.execute(
            "SELECT type, sql FROM sqlite_schema WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
        )
        for kind, ddl in objects:
            assert kind in {"table", "index"}
            if kind == "table":
                assert ddl.endswith("STRICT")
    for sql in (
        "INSERT INTO logs (run_id, name, digest) VALUES (999, 'name', 'digest')",
        "DELETE FROM runs WHERE id = 1",
    ):
        with pytest.raises(Error) as refusal:
            with database.transaction(write=True) as db:
                db.execute(sql)
        assert refusal.value.code == "invalid_request"

    copy = database.root.with_name("copy")
    copy.mkdir()
    shutil.copyfile(database.path, copy / "store.sqlite")
    shutil.copytree(database.blobs, copy / "blobs")
    copied = Database(copy, read_only=True)
    with copied.transaction() as db:
        assert db.execute("SELECT project_id FROM project").fetchone()[0] == project
        assert db.execute("SELECT state_digest FROM checkpoints WHERE id = ?", (checkpoint,)).fetchone()[0] == digest
        assert copied.read_blob(digest, db=db) == b"checkpoint state"
    with pytest.raises(Error) as refusal:
        with copied.transaction(write=True):
            pytest.fail("Opened a writable transaction in a read-only store.")
    assert refusal.value.code == "invalid_request"
    assert not store_work_directory(copy).exists()


def test_rejected_insert_reuses_id_but_committed_id_is_not_reused(database):
    with database.transaction(write=True, create=True) as db:
        assert _judgment(db, "first") == 1
    with pytest.raises(RuntimeError):
        with database.transaction(write=True) as db:
            assert _judgment(db, "reusable") == 2
            raise RuntimeError("abort")
    with database.transaction(write=True) as db:
        assert _judgment(db, "reusable") == 2
    with database.transaction(write=True) as db:
        db.execute("DELETE FROM judgments WHERE id = 2")
    with database.transaction(write=True) as db:
        assert _judgment(db, "next") == 3


@pytest.mark.parametrize(
    ("modify", "code"),
    [
        ("PRAGMA user_version = 99", "unsupported_store"),
        ("PRAGMA application_id = 1", "unsupported_store"),
        ("ALTER TABLE runs ADD COLUMN future_column INTEGER", "invalid_store"),
    ],
)
def test_wrong_sqlite_header_or_schema_is_rejected_without_writes(database, modify, code):
    with database.transaction(write=True, create=True):
        pass
    with closing(sqlite3.connect(database.path)) as db, db:
        db.execute(modify)
    before = database.path.read_bytes()
    for write in (False, True):
        with pytest.raises(Error) as refusal:
            with database.transaction(write=write, create=write):
                pytest.fail("Opened a malformed or unsupported store.")
        assert refusal.value.code == code
    assert database.path.read_bytes() == before
    assert set(database.root.iterdir()) == {database.path, database.blobs}


def test_unsupported_version_in_wal_is_not_checkpointed(database):
    with database.transaction(write=True, create=True):
        pass
    subprocess.run(
        [
            sys.executable, "-c", dedent("""
                import os
                import sqlite3
                import sys

                db = sqlite3.connect(sys.argv[1])
                assert db.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
                db.execute("PRAGMA user_version = 99")
                os._exit(0)
            """),
            str(database.path),
        ],
        check=True,
    )
    wal = database.path.with_name("store.sqlite-wal")
    before = database.path.read_bytes(), wal.read_bytes()
    with pytest.raises(Error) as refusal:
        with database.transaction(write=True):
            pytest.fail("Opened an unsupported version from the WAL.")
    assert refusal.value.code == "unsupported_store"
    assert (database.path.read_bytes(), wal.read_bytes()) == before


def test_known_sqlite_recovers_interrupted_rollback_journal(database):
    with database.transaction(write=True, create=True) as db:
        project = db.execute("SELECT project_id FROM project").fetchone()[0]
    subprocess.run(
        [
            sys.executable, "-c", dedent("""
                import os
                import sqlite3
                import sys

                db = sqlite3.connect(sys.argv[1])
                db.executescript(
                    "PRAGMA cache_size = 2; BEGIN IMMEDIATE;"
                    "UPDATE project SET project_id = 'tentative';"
                )
                db.executemany(
                    "INSERT INTO requests VALUES (?, 'judge', ?, '{}')",
                    ((str(i), ' ' * 4000) for i in range(40)),
                )
                os._exit(0)
            """),
            str(database.path),
        ],
        check=True,
    )
    assert database.path.with_name("store.sqlite-journal").is_file()
    with pytest.raises(Error) as refusal:
        with database.observe():
            pytest.fail("Read an unrecovered rollback journal.")
    assert refusal.value.code == "invalid_store"
    with database.observe(recover=True) as db:
        assert db.execute("PRAGMA query_only").fetchone()[0] == 1
        assert db.execute("SELECT project_id FROM project").fetchone()[0] == project
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 0
    assert not database.path.with_name("store.sqlite-journal").exists()


@pytest.mark.parametrize("shared_by", [None, "source", "log", "sample", "evaluation_blob"])
def test_collection_considers_only_retaining_references(database, shared_by):
    _, checkpoint, digest = _checkpoint(database, shared_by=shared_by)
    _drop_state(database, checkpoint)
    database.collect_blob(digest)
    with database.transaction() as db:
        row = db.execute("SELECT original_state_digest, state_digest FROM checkpoints").fetchone()
        assert tuple(row) == (digest, None)
        assert db.execute("SELECT result FROM requests WHERE request_id = 'read'").fetchone()[0] == (
            json_text({"state_digest": digest})
        )
        assert database.retained(db, digest) == (shared_by is not None)
    assert (database.blobs / digest).exists() == (shared_by is not None)


def test_collection_takes_new_references_into_account(database):
    run, checkpoint, digest = _checkpoint(database)
    _drop_state(database, checkpoint)
    with database.transaction(write=True) as db:
        assert database.put_blob(db, b"checkpoint state") == digest
        db.execute(
            "INSERT INTO checkpoints (run_id, ordinal, original_state_digest, state_digest) VALUES (?, 1, ?, ?)",
            (run, digest, digest),
        )
    database.collect_blob(digest)
    assert database.read_blob(digest) == b"checkpoint state"


@pytest.mark.parametrize("missing", [False, True])
def test_retained_blob_is_verified_and_cannot_be_replaced(database, missing):
    _, _, digest = _checkpoint(database)
    path = database.blobs / digest
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"corrupt")
    with pytest.raises(Error) as refusal:
        database.read_blob(digest)
    assert refusal.value.code == "invalid_store"
    with pytest.raises(Error) as refusal:
        with database.transaction(write=True) as db:
            database.put_blob(db, b"checkpoint state")
    assert refusal.value.code == "invalid_store"
    if missing:
        assert not path.exists()
    else:
        assert path.read_bytes() == b"corrupt"


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_reader_that_saw_reference_can_read_before_collection(database, journal):
    _, checkpoint, digest = _checkpoint(database)
    if journal == "wal":
        with closing(sqlite3.connect(database.path)) as sqlite:
            assert sqlite.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
    writer_started = Event()
    update_staged = Event()

    def delete():
        writer_started.set()
        with database.transaction(write=True) as db:
            db.execute("UPDATE checkpoints SET state_digest = NULL WHERE id = ?", (checkpoint,))
            update_staged.set()
        database.collect_blob(digest)

    reader = Database(database.root, read_only=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with reader.transaction() as db:
            selected = db.execute("SELECT state_digest FROM checkpoints").fetchone()[0]
            deletion = pool.submit(delete)
            assert writer_started.wait(5)
            if journal == "delete":
                assert update_staged.wait(5)
            # The selected bytes remain accessible even if the removal is
            # already staged in a concurrent writer's SQLite transaction.
            assert reader.read_blob(selected, db=db) == b"checkpoint state"
        deletion.result(5)

    with reader.transaction() as db:
        assert db.execute("SELECT state_digest FROM checkpoints").fetchone()[0] is None
        assert not reader.retained(db, digest)
    assert not (database.blobs / digest).exists()


def test_canonical_json_numbers_order_and_unicode():
    data = {
        "語": [10.0, 1.0, 1, -0.0, 0.01, 0.001, 1.2e20, 5e-324],
        "ab": {"浮動": 1.2345678901234567, "a": None},
    }
    encoded = json_text(data)
    assert encoded == (
        '{"ab":{"a":null,"浮動":1.2345678901234567},'
        '"語":[1e1,1.0,1,-0.0,0.01,1e-3,12e19,5e-324]}'
    )
    decoded = parse_json(encoded)
    assert decoded == data
    assert type(decoded["語"][1]) is float
    assert type(decoded["語"][2]) is int
    assert struct.pack(">d", decoded["語"][3]) == struct.pack(">d", -0.0)
    huge_integer = "9" * 5000
    assert json_text(parse_json(huge_integer)) == huge_integer


@pytest.mark.parametrize(
    ("spellings", "canonical"),
    [
        (("12e-100", "1.2e-99", "0.12e-98"), "12e-100"),
        (("1000000000000000.25", "1000000000000000.3"), "1000000000000000.2"),
        (("1000000000000000.75", "1000000000000000.7"), "1000000000000000.8"),
        (("4e-324", "6e-324"), "5e-324"),
        (("1E+00", "1.000", "100e-2"), "1.0"),
        (("0.0", "0e0"), "0.0"),
        (("-0.0", "-0e0", "-1e-999"), "-0.0"),
    ],
)
def test_equivalent_float_spellings_have_one_canonical_value(spellings, canonical):
    reread = parse_json(canonical)
    assert type(reread) is float
    for spelling in spellings:
        original = parse_json(spelling)
        assert json_text(original) == canonical
        assert struct.pack(">d", original) == struct.pack(">d", reread)


@pytest.mark.parametrize(
    "text",
    ['{"a":1,"a":1}', '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}', "1e999", '"\\ud800"', "[1,]"],
)
def test_json_input_and_store_corruption_have_distinct_errors(text):
    with pytest.raises(Error) as refusal:
        parse_json(text)
    assert refusal.value.code == "invalid_request"
    assert refusal.value.as_dict() == {"code": "invalid_request", "detail": refusal.value.detail}
    with pytest.raises(Error) as corrupt:
        stored_json(text, "reason")
    assert corrupt.value.code == "invalid_store"


@pytest.mark.parametrize("value", [True, 1.0, 2**63, -(2**63) - 1])
def test_sql_integers_enforce_the_type_and_range(value):
    with pytest.raises(Error) as refusal:
        integer(value, "ordinal")
    assert refusal.value.code == "invalid_request"
