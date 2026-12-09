"""Convert an offline SQLite Store into a new DuckDB Store."""

import fcntl
import shutil
import sqlite3
from contextlib import closing, contextmanager
from graphlib import TopologicalSorter
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import _duckdb as duckdb

from automl.paths import STORE_STAGING_PREFIX, store_work_directory, sync_path

from .database import STORE_FILENAME, _file_identity, _open_blob, _stored_digest
from .duckdb_backend import open_database, require_engine, validate_references
from .values import Error, invalid, nonempty


_SQLITE_APPLICATION_ID = 1095584817
_SQLITE_NAME = "store.sqlite"
_BASE_VERSION = 2
_CONTROL_VERSION = 3
_SQLITE_HEADER = b"SQLite format 3\0"
_BATCH_SIZE = 8192
_TYPES = {"INTEGER": "BIGINT", "TEXT": "VARCHAR"}
_RETAINED_DIGESTS = """
    SELECT source_digest AS digest FROM runs
    UNION SELECT state_digest FROM checkpoints WHERE state_digest IS NOT NULL
    UNION SELECT digest FROM logs
    UNION SELECT digest FROM samples WHERE digest IS NOT NULL
    UNION SELECT digest FROM evaluation_blobs
"""
_USAGE_TAILS = "SELECT run_id, process, max(position) FROM usages GROUP BY run_id, process"


def _sql(filename):
    return Path(__file__).with_name(filename).read_text(encoding="utf-8")


def _sqlite_objects(db):
    return {
        name: " ".join(sql.split()) for name, sql in db.execute(
            "SELECT name, sql FROM sqlite_schema WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
        )
    }


def _sqlite_sidecars(path):
    return any(_file_identity(path.with_name(path.name + suffix)) is not None
               for suffix in ("-wal", "-shm", "-journal"))


def _check_sqlite_snapshot(path, identity):
    if _sqlite_sidecars(path):
        raise Error(
            "invalid_store",
            "The SQLite Store has journal files. Use the old release to recover and close it before copying.",
        )
    if _file_identity(path) != identity:
        raise Error("invalid_store", "The SQLite Store file changed during conversion.")


def _validate_sqlite(db):
    application_id, version = db.execute(
        "SELECT application_id, user_version FROM pragma_application_id, pragma_user_version"
    ).fetchone()
    if application_id != _SQLITE_APPLICATION_ID or version not in (_BASE_VERSION, _CONTROL_VERSION):
        raise Error("unsupported_store", "The SQLite application ID or schema version is unsupported.")
    with closing(sqlite3.connect(":memory:")) as expected:
        expected.executescript(_sql("schema.sql"))
        if version == _CONTROL_VERSION:
            expected.executescript(_sql("run_control_schema.sql"))
        if _sqlite_objects(db) != _sqlite_objects(expected):
            raise Error("invalid_store", "The SQLite Store objects do not match the expected schema.")
    if db.execute("PRAGMA encoding").fetchone() != ("UTF-8",):
        raise Error("invalid_store", "The SQLite Store must use UTF-8 encoding.")
    identity = db.execute("SELECT singleton, project_id FROM project").fetchall()
    if len(identity) != 1 or identity[0][0] != 1:
        raise Error("invalid_store", "The SQLite Store must contain one project identity.")
    try:
        project_id = nonempty(identity[0][1], "project_id")
    except Error as error:
        raise Error("invalid_store", "The SQLite project identity is invalid.") from error
    run = db.execute("SELECT id FROM runs WHERE state IN ('accepted', 'running') ORDER BY id LIMIT 1").fetchone()
    if run is not None:
        raise Error(
            "invalid_store",
            f"SQLite run {run[0]} is nonterminal. Finish or recover it with the old release before copying.",
        )
    # Ordered copies can use SQLite's indexes. Check their correspondence
    # with the table rows before relying on those scans for verification.
    if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise Error("invalid_store", "The SQLite Store failed the database integrity check.")
    violation = db.execute("PRAGMA foreign_key_check").fetchone()
    if violation is not None:
        raise Error("invalid_store", f"The SQLite Store contains an invalid reference in {violation[0]}.")
    return version, project_id


@contextmanager
def _sqlite_snapshot(source):
    path = source / _SQLITE_NAME
    identity = _file_identity(path)
    if identity is None:
        raise Error("not_found", "The source SQLite Store database does not exist.")
    if path.is_symlink() or not path.is_file():
        raise Error("invalid_store", "The SQLite Store database must be a regular file.")
    _check_sqlite_snapshot(path, identity)
    # Opening even a mode=ro connection can create sidecars for a clean WAL-mode
    # database. Check the persistent file format before SQLite opens the path.
    with path.open("rb") as file:
        header = file.read(20)
    if len(header) != 20 or not header.startswith(_SQLITE_HEADER):
        raise Error("invalid_store", "The source file has no SQLite database header.")
    if header[18:20] != b"\x01\x01":
        raise Error(
            "invalid_store",
            "The SQLite Store must use rollback journaling. Leave WAL mode on a maintenance copy first.",
        )
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0)) as db:
        # Pin the source rows and their retained blob references throughout the copy.
        db.execute("BEGIN")
        version, project_id = _validate_sqlite(db)
        _check_sqlite_snapshot(path, identity)
        yield db, version, project_id, identity


def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


def _table_layouts(db):
    layouts = {}
    for (table,) in db.execute(
        "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT GLOB 'sqlite_*' ORDER BY name"
    ):
        columns = db.execute(f"PRAGMA table_info({_identifier(table)})").fetchall()
        names = ", ".join(_identifier(column[1]) for column in columns)
        types = [_TYPES[column[2]] for column in columns]
        primary_key = sorted((column[5], _identifier(column[1])) for column in columns if column[5])
        order = ", ".join(name for _, name in primary_key)
        select = f"SELECT {names} FROM {_identifier(table)} ORDER BY {order}"
        layouts[table] = (names, types, select)
    return layouts


def _copy_tables(source, target, layouts):
    dependencies = {table: set() for table in layouts}
    for child, parent in target.execute(
        "SELECT table_name, referenced_table FROM duckdb_constraints() WHERE constraint_type = 'FOREIGN KEY'"
    ).fetchall():
        if child in dependencies:
            dependencies[child].add(parent)
    for table in TopologicalSorter(dependencies).static_order():
        names, types, select = layouts[table]
        columns = ", ".join(f"unnest(?::{kind}[])" for kind in types)
        insert = f"INSERT INTO {_identifier(table)} ({names}) SELECT {columns}"
        old_rows = source.execute(select)
        while rows := old_rows.fetchmany(_BATCH_SIZE):
            target.execute(insert, [list(column) for column in zip(*rows)])


def _copy_id_counters(source, target):
    counters = dict(target.execute("SELECT table_name, last_value FROM store_ids").fetchall())
    seen = set()
    for name, value in source.execute("SELECT name, seq FROM sqlite_sequence"):
        if name not in counters or name in seen or type(value) is not int or value < 0:
            raise Error("invalid_store", "The SQLite Store allocation counters are invalid.")
        counters[name] = value
        seen.add(name)
    for name, value in counters.items():
        # SQLite's INTEGER PRIMARY KEY AUTOINCREMENT columns alias rowid.
        maximum, = source.execute(f"SELECT COALESCE(MAX(rowid), 0) FROM {_identifier(name)}").fetchone()
        if value < maximum:
            raise Error("invalid_store", f"The SQLite allocation counter for {name} is behind the recorded IDs.")
        target.execute("UPDATE store_ids SET last_value = ? WHERE table_name = ?", (value, name))
    return counters


def _verify_rows(old_rows, new_rows, table):
    count = 0
    while True:
        expected = old_rows.fetchmany(_BATCH_SIZE)
        if new_rows.fetchmany(_BATCH_SIZE) != expected:
            raise Error("migration_failed", f"Copied rows in {table} differ from the SQLite Store.")
        if not expected:
            return count
        count += len(expected)


def _copy_database(source, database, temp, version):
    layouts = _table_layouts(source)
    with closing(open_database(database, temp_directory=temp)) as target:
        target.execute(_sql("duckdb_schema.sql"))
        if version == _CONTROL_VERSION:
            target.execute(_sql("duckdb_run_control_schema.sql"))
        target.execute("INSERT INTO store_metadata VALUES (1, ?, ?)", (_SQLITE_APPLICATION_ID, version))
        _copy_tables(source, target, layouts)
        target.execute("INSERT INTO usage_heads " + _USAGE_TAILS)
        counters = _copy_id_counters(source, target)
        validate_references(target)
        target.execute("CHECKPOINT")
    sync_path(database)
    with closing(open_database(database, temp_directory=temp, read_only=True)) as target:
        marker = target.execute("SELECT singleton, application_id, schema_version FROM store_metadata").fetchall()
        if marker != [(1, _SQLITE_APPLICATION_ID, version)]:
            raise Error("migration_failed", "The DuckDB Store metadata did not survive reopening.")
        if dict(target.execute("SELECT table_name, last_value FROM store_ids").fetchall()) != counters:
            raise Error("migration_failed", "The DuckDB Store allocation counters did not survive reopening.")
        _verify_rows(
            source.execute(_USAGE_TAILS + " ORDER BY run_id, process"),
            target.execute("SELECT run_id, process, position FROM usage_heads ORDER BY run_id, process"),
            "usage_heads",
        )
        return {
            table: _verify_rows(source.execute(select), target.execute(select), table)
            for table, (_, _, select) in layouts.items()
        }


def _copy_blobs(db, source, target):
    target.mkdir()
    count = size = 0
    for (value,) in db.execute(_RETAINED_DIGESTS):
        digest = _stored_digest(value)
        destination = target / digest
        with _open_blob(source, digest) as old, destination.open("xb") as new:
            shutil.copyfileobj(old, new, length=1024 * 1024)
        with destination.open("rb") as copied:
            if file_digest(copied, "sha256").hexdigest() != digest:
                raise Error("invalid_store", f"Retained blob {digest} does not match its SHA-256.")
        sync_path(destination)
        size += destination.stat().st_size
        count += 1
    sync_path(target)
    return count, size


def _publish(staged, destination):
    lock = store_work_directory(destination) / "bootstrap.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if _file_identity(destination) is not None:
            raise invalid("The destination Store path already exists.")
        # The same lock guards first publication by Store. A populated directory
        # is also protected by the filesystem's directory rename rules.
        staged.rename(destination)
        sync_path(destination.parent)


def migrate_sqlite_store(source_store, destination_store):
    """Verify and copy a stopped SQLite Store, then publish its new directory."""
    require_engine()
    source = Path(source_store).resolve()
    supplied = Path(destination_store)
    destination = supplied.parent.resolve() / supplied.name
    try:
        if destination.is_relative_to(source) or _file_identity(destination) is not None:
            raise invalid("The destination must be a new directory outside the source Store.")
        if store_work_directory(destination).resolve().is_relative_to(source):
            raise invalid("The destination work area must lie outside the source Store.")
        with _sqlite_snapshot(source) as (old, version, project_id, source_identity):
            source_database = source / _SQLITE_NAME
            created_parents = []
            for directory in destination.parents:
                if directory.exists():
                    break
                created_parents.append(directory)
            destination.parent.mkdir(parents=True, exist_ok=True)
            for directory in reversed(created_parents):
                sync_path(directory.parent)
            with TemporaryDirectory(prefix=STORE_STAGING_PREFIX, dir=destination.parent) as workspace:
                workspace = Path(workspace)
                staged = workspace / "store"
                staged.mkdir()
                counts = _copy_database(old, staged / STORE_FILENAME, workspace / "temp", version)
                blob_count, blob_size = _copy_blobs(old, source / "blobs", staged / "blobs")
                _check_sqlite_snapshot(source_database, source_identity)
                sync_path(staged)
                _publish(staged, destination)
    except sqlite3.DatabaseError as error:
        raise Error("invalid_store", f"Cannot read the SQLite Store ({error}).") from error
    except duckdb.Error as error:
        raise Error("migration_failed", f"Cannot create or verify the DuckDB Store ({error}).") from error
    except OSError as error:
        raise Error("migration_failed", f"Cannot copy or publish the Store ({error}).") from error
    return {
        "source": str(source), "destination": str(destination), "sqlite_schema_version": version,
        "project_id": project_id, "row_counts": counts,
        "retained_blob_count": blob_count, "retained_blob_bytes": blob_size,
    }
