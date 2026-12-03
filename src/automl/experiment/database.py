"""The SQLite and content-addressed byte storage used by Store."""

import fcntl
import os
import sqlite3
import stat
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from automl.paths import store_work_directory, sync_path

from .values import Error, digest_bytes, digest_text, invalid, nonempty


APPLICATION_ID = 1095584817
SCHEMA_VERSION = 1
_SCHEMA = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
# sqlite3.executescript commits a preceding transaction. Put BEGIN inside
# the script so schema creation and the first accepted operation commit together.
_CREATE = _SCHEMA.replace("PRAGMA encoding = 'UTF-8';", "PRAGMA encoding = 'UTF-8';\nBEGIN IMMEDIATE;", 1)
_TABLES = {
    definition.split()[2]: " ".join(definition.split())
    for definition in _SCHEMA.split(";")
    if definition.lstrip().startswith("CREATE TABLE ")
}
_LOCK_TIMEOUT = 60
_RETAINED = """
    SELECT 1 FROM runs WHERE source_digest = ?
    UNION ALL SELECT 1 FROM checkpoints WHERE state_digest = ?
    UNION ALL SELECT 1 FROM logs WHERE digest = ?
    UNION ALL SELECT 1 FROM samples WHERE digest = ?
    UNION ALL SELECT 1 FROM evaluation_blobs WHERE digest = ?
    LIMIT 1
"""


class _Connection(sqlite3.Connection):
    blob_directory: Path
    writable: bool


def _is_busy(error):
    return (getattr(error, "sqlite_errorcode", 0) & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _needs_rollback(error):
    return getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_READONLY_ROLLBACK


def _validate_version(application, version):
    if application != APPLICATION_ID or version != SCHEMA_VERSION:
        raise Error("unsupported_store", "The SQLite application ID or schema version is unsupported.")


def _read_version(db):
    application, version = db.execute(
        "SELECT application_id, user_version FROM pragma_application_id, pragma_user_version"
    ).fetchone()
    _validate_version(application, version)


def _validate(db):
    _read_version(db)
    if db.execute("PRAGMA encoding").fetchone()[0] != "UTF-8":
        raise Error("invalid_store", "The store must use UTF-8 encoding.")
    objects = {
        row["name"]: " ".join(row["sql"].split())
        for row in db.execute(
            "SELECT name, sql FROM sqlite_schema WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
        )
    }
    if objects != _TABLES:
        raise Error("invalid_store", "The store tables do not match the expected schema.")
    project = db.execute("SELECT singleton, project_id FROM project").fetchall()
    if len(project) != 1 or project[0]["singleton"] != 1:
        raise Error("invalid_store", "The store must contain one project identity.")
    try:
        nonempty(project[0]["project_id"], "project_id")
    except Error as error:
        raise Error("invalid_store", "The store project identity must be a nonempty UTF-8 string.") from error


def _read_file(directory, digest):
    # A canonical byte file is regular and cannot redirect storage or
    # collection to another path through a symbolic link.
    folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        descriptor = os.open(digest, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=folder)
        with os.fdopen(descriptor, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise Error("invalid_store", f"Blob {digest} must be a regular file.")
            return source.read()
    finally:
        os.close(folder)


class Database:
    def __init__(self, store_dir, *, read_only=False):
        self.root = Path(store_dir).resolve()
        self.path = self.root / "store.sqlite"
        self.blobs = self.root / "blobs"
        self.read_only = read_only
        self._bootstrap_lock = store_work_directory(self.root) / "bootstrap.lock"

    def _connect(self, path, *, write, create=False):
        mode = "rwc" if create else "rw" if write else "ro"
        db = sqlite3.connect(
            f"{path.as_uri()}?mode={mode}", uri=True, isolation_level=None,
            timeout=_LOCK_TIMEOUT, factory=_Connection,
        )
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.row_factory = sqlite3.Row
            db.blob_directory = path.parent / "blobs"
            db.writable = write
            return db
        except BaseException:
            db.close()
            raise

    def _exists(self):
        return self.path.exists() or self.path.is_symlink()

    def _has_journal(self):
        return any(self.path.with_name(self.path.name + suffix).exists() for suffix in ("-wal", "-journal"))

    def wait_for_bootstrap(self):
        """Wait for a first acceptance to publish its database or roll back."""
        try:
            lock = self._bootstrap_lock.open("rb")
        except FileNotFoundError:
            return
        with lock:
            fcntl.flock(lock, fcntl.LOCK_SH)

    def _verify_before_recovery(self):
        # A read-write SQLite connection can checkpoint a WAL on close,
        # even when the application did not run any writable SQL. Check
        # versions with a read-only connection before any SQLite recovery.
        try:
            with closing(self._connect(self.path, write=False)) as db:
                _read_version(db)
        except sqlite3.OperationalError as error:
            if not _needs_rollback(error):
                raise
            # An interrupted rollback-journal write needs a writable
            # connection for recovery. The committed schema version is
            # part of the main header and this implementation never edits it.
            with self.path.open("rb") as file:
                header = file.read(72)
            if len(header) != 72 or header[:16] != b"SQLite format 3\0":
                raise Error("invalid_store", "The store SQLite header cannot be read.") from error
            _validate_version(int.from_bytes(header[68:72], "big"), int.from_bytes(header[60:64], "big"))

    @contextmanager
    def _existing(self, *, write):
        if self.path.is_symlink() or not self.path.is_file():
            raise Error("invalid_store", "The store SQLite database must be a regular file.")
        if write and self._has_journal():
            self._verify_before_recovery()
        # A rollback-journal commit waits for every reader that saw the old
        # reference. If the database was put in WAL elsewhere, drain those
        # connections and switch journals before making any changes.
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while True:
            with closing(self._connect(self.path, write=write)) as db, db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                _validate(db)
                if not write or db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    yield db
                    return
                db.rollback()
                try:
                    mode = db.execute("PRAGMA journal_mode = DELETE").fetchone()[0]
                except sqlite3.OperationalError as error:
                    if not _is_busy(error):
                        raise
                    mode = "wal"
                if mode == "delete":
                    db.execute("BEGIN IMMEDIATE")
                    _validate(db)
                    yield db
                    return
            if time.monotonic() >= deadline:
                raise Error("invalid_store", "The SQLite store cannot leave WAL mode while it is in use.")
            time.sleep(0.02)

    def _install(self, staged):
        created_root = not self.root.is_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self.blobs.mkdir(exist_ok=True)
        if self.blobs.is_symlink():
            raise Error("invalid_store", "The store blob directory must be a regular directory.")
        for blob in (staged / "blobs").iterdir():
            try:
                os.link(blob, self.blobs / blob.name)
            except FileExistsError:
                # A crash before publishing the database can leave reusable
                # blobs. Verify the surviving content before any row sees it.
                self.read_blob(blob.name)
        sync_path(self.blobs)
        if created_root:
            sync_path(self.root.parent)
        os.link(staged / self.path.name, self.path)
        sync_path(self.root)

    @contextmanager
    def _create(self):
        self._bootstrap_lock.parent.mkdir(parents=True, exist_ok=True)
        with self._bootstrap_lock.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self._exists():
                with self._existing(write=True) as db:
                    yield db
                return
            if self._has_journal():
                raise Error("invalid_store", "The SQLite database is missing while its journal files remain.")
            # An existing destination may be a mount, so stage on its own
            # filesystem. A missing destination is created only on success.
            parent = self.root if self.root.is_dir() else self.root.parent
            parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".initializing-", dir=parent) as directory:
                staged = Path(directory)
                with closing(self._connect(staged / self.path.name, write=True, create=True)) as db, db:
                    db.executescript(_CREATE)
                    db.execute("INSERT INTO project (singleton, project_id) VALUES (1, ?)", (str(uuid4()),))
                    yield db
                (staged / "blobs").mkdir(exist_ok=True)
                self._install(staged)

    @contextmanager
    def transaction(self, write=False, *, create=False):
        """Yield a row-based connection and commit only on a clean exit."""
        if write and self.read_only:
            raise invalid("The store was opened read-only.")
        if create and not write:
            raise ValueError("Store creation requires a write transaction.")
        try:
            if self._exists():
                with self._existing(write=write) as db:
                    yield db
            elif create:
                with self._create() as db:
                    yield db
            else:
                raise Error("not_found", "The store SQLite database does not exist.")
        except sqlite3.IntegrityError as error:
            raise invalid(f"The record violates a store constraint ({error}).") from error
        except (sqlite3.DatabaseError, OSError) as error:
            raise Error("invalid_store", f"The store transaction could not be completed ({error}).") from error

    @contextmanager
    def observe(self, *, recover=False):
        """Read a snapshot, allowing SQLite rollback recovery for writable callers."""
        with ExitStack() as stack:
            try:
                db = stack.enter_context(self.transaction())
            except Error as error:
                if not recover or self.read_only or not _needs_rollback(error.__cause__):
                    raise
                db = stack.enter_context(self.transaction(write=True))
                db.execute("PRAGMA query_only = ON")
                db.writable = False
            yield db

    def read_blob(self, digest, *, db=None) -> bytes:
        try:
            digest_text(digest, "stored blob digest")
        except Error as error:
            raise Error("invalid_store", "A stored blob digest must be a lowercase SHA-256.") from error
        directory = self.blobs if db is None else db.blob_directory
        try:
            data = _read_file(directory, digest)
        except OSError as error:
            raise Error("invalid_store", f"Retained blob {digest} cannot be read ({error.strerror}).") from error
        if digest_bytes(data) != digest:
            raise Error("invalid_store", f"Retained blob {digest} does not match its SHA-256.")
        return data

    def put_blob(self, db, data) -> str:
        if not db.writable or not db.in_transaction:
            raise RuntimeError("Blob publication requires the store write transaction.")
        digest = digest_bytes(data)
        directory = db.blob_directory
        directory.mkdir(exist_ok=True)
        try:
            prior = _read_file(directory, digest)
        except FileNotFoundError:
            prior = None
        except OSError as error:
            raise Error("invalid_store", f"Blob {digest} cannot be read ({error.strerror}).") from error
        if prior == data:
            return digest
        if self.retained(db, digest):
            raise Error("invalid_store", f"Retained blob {digest} is missing or does not match its SHA-256.")

        temporary_path = None
        try:
            with NamedTemporaryFile(prefix=".writing-", dir=directory, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            temporary_path.replace(directory / digest)
            sync_path(directory)
            sync_path(directory.parent)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return digest

    @staticmethod
    def retained(db, digest) -> bool:
        return db.execute(_RETAINED, (digest,) * 5).fetchone() is not None

    def collect_blob(self, digest):
        """Recheck retention under SQLite's write lock after committing deletion."""
        digest_text(digest, "blob digest")
        try:
            with self.transaction(write=True) as db:
                if self.retained(db, digest):
                    return
                folder = os.open(self.blobs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    try:
                        os.unlink(digest, dir_fd=folder)
                    except FileNotFoundError:
                        return
                    os.fsync(folder)
                finally:
                    os.close(folder)
        except Error:
            # Cleanup is after the receipt has committed. A file with
            # no retention reference is an orphan and may be left behind.
            pass
