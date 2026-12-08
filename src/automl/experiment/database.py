"""The SQLite and content-addressed byte storage used by Store."""

import fcntl
import os
import sqlite3
import stat
import time
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from automl.paths import STORE_STAGING_PREFIX, store_work_directory, sync_path

from .values import Error, digest_bytes, digest_text, invalid, nonempty


APPLICATION_ID = 1095584817
SCHEMA_VERSION = 2
RUN_CONTROL_VERSION = 3
_SCHEMA = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
_RUN_CONTROL_SCHEMA = Path(__file__).with_name("run_control_schema.sql").read_text(encoding="utf-8")
# sqlite3.executescript commits a preceding transaction. Put BEGIN inside
# the script so schema creation and the first accepted operation commit together.
_CREATE = _SCHEMA.replace("PRAGMA encoding = 'UTF-8';", "PRAGMA encoding = 'UTF-8';\nBEGIN IMMEDIATE;", 1)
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
    schema_version: int
    store_root: Path
    database_identity: tuple[int, int]
    project_id: str


class PublicationError(Error):
    """The transaction body finished, but its commit or publication reported an error."""


class PreparedBlobChanged(Exception):
    """Inspect the required retained blobs outside the write transaction."""

    def __init__(self, *digests):
        self.digests = digests


class BlobPreparationNeeded(Exception):
    """Stage bytes before opening another transaction to publish them."""

    def __init__(self, digests):
        self.digests = tuple(digests)


@dataclass(frozen=True)
class PreparedBlob:
    path: Path | None
    digest: str


def blob_digest(content, field):
    if isinstance(content, PreparedBlob):
        return content.digest
    return digest_bytes(content, field)


def _stored_digest(digest):
    try:
        return digest_text(digest, "stored blob digest")
    except Error as error:
        raise Error("invalid_store", "A stored blob digest must be a lowercase SHA-256.") from error


def _is_busy(error):
    return (getattr(error, "sqlite_errorcode", 0) & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _needs_rollback(error):
    return getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_READONLY_ROLLBACK


def _validate_version(application, version):
    if application != APPLICATION_ID or version not in (SCHEMA_VERSION, RUN_CONTROL_VERSION):
        raise Error("unsupported_store", "The SQLite application ID or schema version is unsupported.")


def _read_version(db):
    application, version = db.execute(
        "SELECT application_id, user_version FROM pragma_application_id, pragma_user_version"
    ).fetchone()
    _validate_version(application, version)
    return version


def _schema_objects(db):
    objects = db.execute(
        "SELECT name, sql FROM sqlite_schema WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
    )
    return {name: " ".join(sql.split()) for name, sql in objects}


def _expected_schema(schema):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(schema)
        return _schema_objects(db)


_SCHEMA_OBJECTS = {
    SCHEMA_VERSION: _expected_schema(_SCHEMA),
    RUN_CONTROL_VERSION: _expected_schema(_SCHEMA + _RUN_CONTROL_SCHEMA),
}


def _validate(db):
    db.schema_version = _read_version(db)
    if db.execute("PRAGMA encoding").fetchone()[0] != "UTF-8":
        raise Error("invalid_store", "The store must use UTF-8 encoding.")
    if _schema_objects(db) != _SCHEMA_OBJECTS[db.schema_version]:
        raise Error("invalid_store", "The store objects do not match the expected schema.")
    project = db.execute("SELECT singleton, project_id FROM project").fetchall()
    if len(project) != 1 or project[0]["singleton"] != 1:
        raise Error("invalid_store", "The store must contain one project identity.")
    try:
        db.project_id = nonempty(project[0]["project_id"], "project_id")
    except Error as error:
        raise Error("invalid_store", "The store project identity must be a nonempty UTF-8 string.") from error


def enable_run_control(db):
    """Add the administrative records in the caller's transaction."""
    if db.schema_version == RUN_CONTROL_VERSION:
        return
    # executescript would commit before running the DDL.
    for statement in _RUN_CONTROL_SCHEMA.strip().rstrip(";").split(";"):
        db.execute(statement)
    db.execute(f"PRAGMA user_version = {RUN_CONTROL_VERSION}")
    db.schema_version = RUN_CONTROL_VERSION


def _file_identity(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return _stat_identity(info)


def _stat_identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _place_blob(path, directory, digest):
    path.replace(directory / digest)
    sync_path(directory)
    sync_path(directory.parent)


@contextmanager
def _open_blob(directory, digest):
    # A canonical byte file is regular and cannot redirect storage or
    # collection to another path through a symbolic link.
    folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        descriptor = os.open(digest, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=folder)
        with os.fdopen(descriptor, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise Error("invalid_store", f"Blob {digest} must be a regular file.")
            yield source
    finally:
        os.close(folder)


def _read_file(directory, digest):
    """Return the verified bytes or failure together with the observed identity."""
    identity = None
    try:
        identity = _file_identity(directory / digest)
        with _open_blob(directory, digest) as source:
            identity = _stat_identity(os.fstat(source.fileno()))
            data = source.read()
        if digest_bytes(data) != digest:
            raise Error("invalid_store", f"Retained blob {digest} does not match its SHA-256.")
    except OSError as error:
        return identity, Error("invalid_store", f"Retained blob {digest} cannot be read ({error.strerror}).")
    except Error as error:
        return identity, error
    return identity, data


class Database:
    def __init__(self, store_dir, *, read_only=False):
        self.root = Path(store_dir).resolve()
        self.path = self.root / "store.sqlite"
        self.blobs = self.root / "blobs"
        self.read_only = read_only
        self._bootstrap_lock = store_work_directory(self.root) / "bootstrap.lock"

    def _connect(self, path, *, write, create=False, lock_timeout=_LOCK_TIMEOUT):
        mode = "rwc" if create else "rw" if write else "ro"
        before = None if create else path.stat()
        db = sqlite3.connect(
            f"{path.as_uri()}?mode={mode}", uri=True, isolation_level=None,
            timeout=lock_timeout, factory=_Connection,
        )
        try:
            after = path.stat()
            db.database_identity = (after.st_dev, after.st_ino)
            if before is not None and db.database_identity != (before.st_dev, before.st_ino):
                raise Error("invalid_store", "The store SQLite file was replaced while opening it.")
            db.execute("PRAGMA foreign_keys = ON")
            db.row_factory = sqlite3.Row
            db.blob_directory = path.parent / "blobs"
            db.store_root = self.root
            db.writable = write
            return db
        except BaseException:
            db.close()
            raise

    def _exists(self):
        return _file_identity(self.path) is not None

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

    def _verify_before_recovery(self, *, lock_timeout):
        # A read-write SQLite connection can checkpoint a WAL on close,
        # even when the application did not run any writable SQL. Check
        # versions with a read-only connection before any SQLite recovery.
        try:
            with closing(self._connect(self.path, write=False, lock_timeout=lock_timeout)) as db:
                _read_version(db)
        except sqlite3.OperationalError as error:
            if not _needs_rollback(error):
                raise
            # An interrupted rollback-journal write needs a writable
            # connection for recovery. The committed schema version is
            # part of the main header. Both supported versions use the same
            # rollback recovery path, including an interrupted activation.
            with self.path.open("rb") as file:
                header = file.read(72)
            if len(header) != 72 or header[:16] != b"SQLite format 3\0":
                raise Error("invalid_store", "The store SQLite header cannot be read.") from error
            _validate_version(int.from_bytes(header[68:72], "big"), int.from_bytes(header[60:64], "big"))

    @contextmanager
    def _existing(self, *, write, lock_timeout=_LOCK_TIMEOUT):
        if self.path.is_symlink() or not self.path.is_file():
            raise Error("invalid_store", "The store SQLite database must be a regular file.")
        if write and self._has_journal():
            self._verify_before_recovery(lock_timeout=lock_timeout)
        # A rollback-journal commit waits for every reader that saw the old
        # reference. If the database was put in WAL elsewhere, drain those
        # connections and switch journals before making any changes.
        deadline = time.monotonic() + lock_timeout
        while True:
            with closing(self._connect(self.path, write=write, lock_timeout=lock_timeout)) as db, db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                _validate(db)
                if not write or db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    yield db
                    return
                db.rollback()
                try:
                    mode = db.execute("PRAGMA journal_mode = DELETE").fetchone()[0]
                except sqlite3.OperationalError as error:
                    if lock_timeout == 0 or not _is_busy(error):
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
        self.root.mkdir(parents=True, exist_ok=True)
        self.blobs.mkdir(exist_ok=True)
        if self.blobs.is_symlink():
            raise Error("invalid_store", "The store blob directory must be a regular directory.")
        for blob in (staged / "blobs").iterdir():
            try:
                os.link(blob, self.blobs / blob.name)
            except FileExistsError:
                # The prior publication left bytes without a database.
                # Publish the synchronized bytes from this transaction.
                blob.replace(self.blobs / blob.name)
        sync_path(self.blobs)
        # The directory may have survived an earlier failed publication.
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
            with TemporaryDirectory(prefix=STORE_STAGING_PREFIX, dir=parent) as directory:
                staged = Path(directory)
                with closing(self._connect(staged / self.path.name, write=True, create=True)) as db, db:
                    db.executescript(_CREATE)
                    db.schema_version = SCHEMA_VERSION
                    db.project_id = str(uuid4())
                    db.execute("INSERT INTO project (singleton, project_id) VALUES (1, ?)", (db.project_id,))
                    yield db
                (staged / "blobs").mkdir(exist_ok=True)
                self._install(staged)

    @contextmanager
    def transaction(self, write=False, *, create=False, lock_timeout=_LOCK_TIMEOUT):
        """Yield a row-based connection and commit only on a clean exit."""
        if write and self.read_only:
            raise invalid("The store was opened read-only.")
        if create and not write:
            raise ValueError("Store creation requires a write transaction.")
        publishing = False
        try:
            if self._exists():
                with self._existing(write=write, lock_timeout=lock_timeout) as db:
                    yield db
                    publishing = write
            elif create:
                with self._create() as db:
                    yield db
                    publishing = True
            elif self._has_journal():
                raise Error("invalid_store", "The SQLite database is missing while its journal files remain.")
            else:
                raise Error("not_found", "The store SQLite database does not exist.")
        except (Error, sqlite3.DatabaseError, OSError) as error:
            if isinstance(error, Error):
                if not publishing:
                    raise
                code, detail = error.code, error.detail
            elif isinstance(error, sqlite3.IntegrityError):
                code, detail = "invalid_request", f"The record violates a store constraint ({error})."
            else:
                code, detail = "invalid_store", f"The store transaction could not be completed ({error})."
            kind = PublicationError if publishing else Error
            raise kind(code, detail) from error

    def sync_publication(self):
        """Finish synchronization before replaying a recorded write result."""
        sync_path(self.path)
        sync_path(self.blobs)
        sync_path(self.root)

    @contextmanager
    def observe(self, *, recover=False, lock_timeout=_LOCK_TIMEOUT):
        """Read a snapshot, allowing SQLite rollback recovery for writable callers."""
        with ExitStack() as stack:
            try:
                db = stack.enter_context(self.transaction(lock_timeout=lock_timeout))
            except Error as error:
                if not recover or self.read_only or not _needs_rollback(error.__cause__):
                    raise
                db = stack.enter_context(self.transaction(write=True, lock_timeout=lock_timeout))
                db.execute("PRAGMA query_only = ON")
                db.writable = False
            yield db

    def retry_blob_read(self, read):
        """Read the needed bytes after rolling back any transaction that selected them."""
        observed_reads = {}
        while True:
            try:
                return read(observed_reads)
            except PreparedBlobChanged as request:
                observed_reads = {
                    digest: _read_file(self.blobs, digest) for digest in request.digests
                }

    def read_blob(self, digest, *, db=None, observed_reads=None) -> bytes:
        digest = _stored_digest(digest)
        if observed_reads is None:
            directory = self.blobs if db is None else db.blob_directory
            _, data = _read_file(directory, digest)
        else:
            if digest not in observed_reads:
                raise PreparedBlobChanged(digest)
            identity, data = observed_reads[digest]
            self._require_blob_identity(db, digest, identity)
        if isinstance(data, Error):
            raise data
        return data

    @contextmanager
    def prepare_blob(self, data, *, digest=None):
        """Write the checked bytes on the destination filesystem before admission."""
        if digest is None:
            digest = digest_bytes(data)
        parent = self.root if self.root.is_dir() else self.root.parent
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=STORE_STAGING_PREFIX, dir=parent) as directory:
            path = Path(directory) / digest
            with path.open("xb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            yield PreparedBlob(path, digest)

    def observe_blob(self, digest):
        """Check a blob's bytes without holding a database transaction."""
        digest = _stored_digest(digest)
        try:
            identity = _file_identity(self.blobs / digest)
        except OSError as error:
            raise Error("invalid_store", f"Retained blob {digest} cannot be inspected ({error.strerror}).") from error
        try:
            with _open_blob(self.blobs, digest) as source:
                before = _stat_identity(os.fstat(source.fileno()))
                actual = file_digest(source, "sha256").hexdigest()
                after = _stat_identity(os.fstat(source.fileno()))
        except FileNotFoundError:
            return None, False
        except (Error, OSError):
            # Recheck the identity seen before the attempted read. A
            # replacement during observation must be verified on retry.
            return identity, False
        return before, before == after and actual == digest

    def require_blob(self, db, digest, *, observed_blobs=None):
        """Verify a retained blob or recheck the identity of the bytes verified before admission."""
        if observed_blobs is None:
            self.read_blob(digest, db=db)
            return
        digest = _stored_digest(digest)
        if digest not in observed_blobs:
            raise PreparedBlobChanged(digest)
        identity, matches = observed_blobs[digest]
        self._require_blob_identity(db, digest, identity)
        if not matches:
            raise Error("invalid_store", f"Retained blob {digest} is missing or does not match its SHA-256.")

    @staticmethod
    def _require_blob_identity(db, digest, identity):
        try:
            if db.blob_directory.is_symlink():
                raise Error("invalid_store", "The store blob directory must be a regular directory.")
            current = _file_identity(db.blob_directory / digest)
        except OSError as error:
            raise Error("invalid_store", f"Retained blob {digest} cannot be inspected ({error.strerror}).") from error
        if current != identity:
            raise PreparedBlobChanged(digest)

    def publish_prepared_blob(self, db, prepared, observed_blobs):
        if not db.writable or not db.in_transaction:
            raise RuntimeError("Blob publication requires the store write transaction.")
        directory, digest = db.blob_directory, prepared.digest
        if directory.is_symlink():
            raise Error("invalid_store", "The store blob directory must be a regular directory.")
        if self.retained(db, digest):
            self.require_blob(db, digest, observed_blobs=observed_blobs)
            return digest
        if prepared.path is None:
            raise BlobPreparationNeeded((digest,))
        directory.mkdir(exist_ok=True)
        # Keep the stage file for a retry if a later input changed and the
        # caller rolls back. Its bytes were synchronized during preparation.
        link = directory / f".writing-{uuid4().hex}"
        os.link(prepared.path, link)
        try:
            _place_blob(link, directory, digest)
        finally:
            link.unlink(missing_ok=True)
        # Further references in this transaction can use the staged file's
        # identity after its inode was linked into the blob directory.
        observed_blobs[digest] = (_file_identity(prepared.path), True)
        return digest

    def put_blob(self, db, data, *, observed_blobs=None) -> str:
        if not db.writable or not db.in_transaction:
            raise RuntimeError("Blob publication requires the store write transaction.")
        if isinstance(data, PreparedBlob):
            return self.publish_prepared_blob(db, data, observed_blobs)

        digest = digest_bytes(data)
        directory = db.blob_directory
        if directory.is_symlink():
            raise Error("invalid_store", "The store blob directory must be a regular directory.")
        directory.mkdir(exist_ok=True)
        if self.retained(db, digest):
            self.require_blob(db, digest)
            return digest

        # A previous write may have renamed an orphan and failed before
        # synchronizing its directory. Establish durability for every new reference.
        temporary_path = None
        try:
            with NamedTemporaryFile(prefix=".writing-", dir=directory, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            _place_blob(temporary_path, directory, digest)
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
        with self.transaction(write=True) as db:
            if not self.retained(db, digest):
                folder = os.open(self.blobs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    try:
                        os.unlink(digest, dir_fd=folder)
                    except FileNotFoundError:
                        pass
                    # An earlier attempt may have unlinked the file but stopped
                    # before syncing the directory.
                    os.fsync(folder)
                finally:
                    os.close(folder)
            db.execute("DELETE FROM blob_collection_queue WHERE digest = ?", (digest,))

    def collect_pending_blobs(self):
        with self.transaction() as db:
            pending = db.execute("SELECT digest FROM blob_collection_queue ORDER BY digest").fetchall()
        failure = None
        for (digest,) in pending:
            try:
                self.collect_blob(digest)
            except Error as error:
                if failure is None:
                    failure = digest, error
        if failure is not None:
            digest, error = failure
            raise Error("blob_collection_failed", f"Could not collect blob {digest}: {error.detail}") from error
