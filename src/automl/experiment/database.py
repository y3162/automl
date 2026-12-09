"""Store transactions and content-addressed byte storage."""

import fcntl
import os
import stat
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from automl.paths import STORE_STAGING_PREFIX, store_work_directory, sync_path

from . import manager
from .values import Error, digest_bytes, digest_text, invalid, nonempty


APPLICATION_ID = 1095584817
SCHEMA_VERSION = 2
RUN_CONTROL_VERSION = 3
STORE_FILENAME = manager.STORE_FILENAME
_LEGACY_FILENAMES = ("store.sqlite", "history.sqlite3")
_BOOTSTRAP_MARKER = ".automl-store-bootstrap"
_WAL_SUFFIXES = (".wal", ".wal.checkpoint", ".wal.recovery")
_LOCK_TIMEOUT = 60
_RETAINED = """
    SELECT 1 FROM runs WHERE source_digest = ?
    UNION ALL SELECT 1 FROM checkpoints WHERE state_digest = ?
    UNION ALL SELECT 1 FROM logs WHERE digest = ?
    UNION ALL SELECT 1 FROM samples WHERE digest = ?
    UNION ALL SELECT 1 FROM evaluation_blobs WHERE digest = ?
    LIMIT 1
"""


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
    return isinstance(error, manager.BusyError)


def _validate_version(application, version):
    if application != APPLICATION_ID or version not in (SCHEMA_VERSION, RUN_CONTROL_VERSION):
        raise Error("unsupported_store", "The Store application ID or schema version is unsupported.")


def _read_version(db):
    rows = db.execute("SELECT singleton, application_id, schema_version FROM store_metadata").fetchall()
    if len(rows) != 1 or rows[0][0] != 1:
        raise Error("invalid_store", "The store must contain one format marker.")
    _, application, version = rows[0]
    _validate_version(application, version)
    return version


def _project_id(singleton, project_id):
    if singleton != 1:
        raise Error("invalid_store", "The store must contain one project identity.")
    try:
        return nonempty(project_id, "project_id")
    except Error as error:
        raise Error("invalid_store", "The store project identity must be a nonempty UTF-8 string.") from error


def _validate(db):
    # Both values are read in the operation's snapshot, including the schema
    # version of an administrative upgrade concurrent with a reader.
    rows = db.execute(
        "SELECT m.singleton, m.application_id, m.schema_version, p.singleton, p.project_id "
        "FROM store_metadata AS m CROSS JOIN project AS p"
    ).fetchall()
    if len(rows) != 1 or rows[0][0] != 1:
        raise Error("invalid_store", "The store must contain one format marker and one project identity.")
    _, application, version, singleton, project_id = rows[0]
    _validate_version(application, version)
    db.schema_version = version
    db.project_id = _project_id(singleton, project_id)


@lru_cache(maxsize=2)
def _ddl(name):
    return Path(__file__).with_name(name).read_text(encoding="utf-8")


def _apply_ddl(db, name):
    for statement in _ddl(name).split(";"):
        if statement.strip():
            db.execute(statement)


def _schema_objects(db):
    rows = db.execute("""
        SELECT 'table', schema_name, table_name, sql FROM duckdb_tables()
        WHERE database_name = current_database() AND NOT internal
        UNION ALL SELECT 'index', schema_name, index_name, sql FROM duckdb_indexes()
        WHERE database_name = current_database()
        UNION ALL SELECT 'view', schema_name, view_name, sql FROM duckdb_views()
        WHERE database_name = current_database() AND NOT internal
        UNION ALL SELECT 'schema', schema_name, schema_name, NULL FROM duckdb_schemas()
        WHERE database_name = current_database() AND NOT internal
        UNION ALL SELECT 'sequence', schema_name, sequence_name, sql FROM duckdb_sequences()
        WHERE database_name = current_database()
    """).fetchall()
    # DuckDB may spell the default schema explicitly in foreign keys that
    # were persisted by a different engine version.
    return {
        (kind, schema, name, sql.replace("REFERENCES main.", "REFERENCES ") if kind == "table" else sql)
        for kind, schema, name, sql in rows
    }


@lru_cache(maxsize=2)
def _expected_schema(version):
    from .duckdb_backend import open_database

    # Generate both sides with the same engine so catalog formatting differences
    # between supported DuckDB releases do not masquerade as Store changes.
    with closing(open_database(":memory:")) as db:
        _apply_ddl(db, "duckdb_schema.sql")
        if version == RUN_CONTROL_VERSION:
            _apply_ddl(db, "duckdb_run_control_schema.sql")
        return _schema_objects(db)


def _validate_catalog(db):
    """Verify an existing Store from the owner's read-only preflight connection."""
    from .duckdb_backend import duckdb

    try:
        version = _read_version(db)
    except (duckdb.CatalogException, duckdb.BinderException) as error:
        raise Error("unsupported_store", "The DuckDB file is missing its Store format marker.") from error
    if _schema_objects(db) != _expected_schema(version):
        raise Error("invalid_store", "The DuckDB objects do not match the expected Store schema.")
    project = db.execute("SELECT singleton, project_id FROM project").fetchall()
    if len(project) != 1:
        raise Error("invalid_store", "The store must contain one project identity.")
    _project_id(*project[0])


def _initialize(db):
    _apply_ddl(db, "duckdb_schema.sql")
    db.schema_version = SCHEMA_VERSION
    db.project_id = str(uuid4())
    db.execute("INSERT INTO store_metadata VALUES (1, ?, ?)", (APPLICATION_ID, SCHEMA_VERSION))
    db.execute("INSERT INTO project (singleton, project_id) VALUES (1, ?)", (db.project_id,))


def enable_run_control(db):
    """Add the administrative records in the caller's transaction."""
    if db.schema_version == RUN_CONTROL_VERSION:
        return
    _apply_ddl(db, "duckdb_run_control_schema.sql")
    db.execute("UPDATE store_metadata SET schema_version = ? WHERE singleton = 1", (RUN_CONTROL_VERSION,))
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


def wal_paths(path):
    return tuple(path.with_name(path.name + suffix) for suffix in _WAL_SUFFIXES)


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
        self.path = self.root / STORE_FILENAME
        self.blobs = self.root / "blobs"
        self.read_only = read_only
        self._bootstrap_lock = store_work_directory(self.root) / "bootstrap.lock"
        self._bootstrap_marker = self.root / _BOOTSTRAP_MARKER
        self._wals = wal_paths(self.path)

    def _connect(
        self, path, *, write, create=False, lock_timeout=_LOCK_TIMEOUT, exclusive_blobs=False,
        settle_write=False, rpc_deadline=None,
    ):
        db = manager.connect(
            self.root, path, write=write, create=create, lock_timeout=lock_timeout,
            exclusive_blobs=exclusive_blobs, settle_write=settle_write, rpc_deadline=rpc_deadline,
        )
        db.blob_directory = path.parent / "blobs"
        db.store_root = self.root
        db.writable = write
        return db

    def _exists(self):
        return _file_identity(self.path) is not None

    def _check_missing(self):
        for name in _LEGACY_FILENAMES:
            path = self.root / name
            if _file_identity(path) is not None:
                raise Error("unsupported_store", f"Found a legacy SQLite Store at {path}.")
            if any(_file_identity(self.root / (name + suffix)) is not None
                   for suffix in ("-wal", "-journal", "-shm")):
                raise Error("invalid_store", "The legacy SQLite database is missing while its sidecars remain.")
        if any(_file_identity(path) is not None for path in self._wals) and not self._exists():
            raise Error("invalid_store", "The DuckDB Store is missing while its WAL remains.")
        if not self.root.exists():
            return
        if not self.root.is_dir():
            raise Error("invalid_store", "The Store path must be a directory.")
        for child in self.root.iterdir():
            identity = _file_identity(child)
            # A concurrent publisher can finish while a reader observes the directory.
            if identity is None:
                continue
            if (child == self.path or child in self._wals) and self._exists():
                return
            if child == self._bootstrap_marker and stat.S_ISREG(identity[2]):
                continue
            if stat.S_ISDIR(identity[2]):
                if child.name.startswith(STORE_STAGING_PREFIX):
                    continue
                if child == self.blobs and (
                    not any(child.iterdir()) or self._bootstrap_marker.is_file() or self._exists()
                ):
                    continue
            raise Error("invalid_store", f"The Store database is missing with an unexpected entry at {child}.")

    def _check_existing(self):
        identity = _file_identity(self.path)
        if identity is None or not stat.S_ISREG(identity[2]):
            raise Error("invalid_store", "The Store DuckDB database must be a regular file.")
        return identity[:2]

    def wait_for_bootstrap(self):
        """Wait for a first acceptance to publish its database or roll back."""
        try:
            lock = self._bootstrap_lock.open("rb")
        except FileNotFoundError:
            return
        with lock:
            fcntl.flock(lock, fcntl.LOCK_SH)

    @contextmanager
    def _existing(self, *, write, lock_timeout, exclusive_blobs, settle_write, rpc_deadline):
        identity = self._check_existing()
        with closing(self._connect(
            self.path, write=write, lock_timeout=lock_timeout,
            exclusive_blobs=exclusive_blobs, settle_write=settle_write, rpc_deadline=rpc_deadline,
        )) as db, db:
            if db.database_identity != identity:
                raise Error("invalid_store", "The Store DuckDB file was replaced while opening it.")
            _validate(db)
            yield db

    def _install(self, staged):
        self.root.mkdir(parents=True, exist_ok=True)
        # Distinguish our own interrupted publication from a Store that has
        # lost its database. This intent precedes any published blob names.
        try:
            self._bootstrap_marker.touch(exist_ok=False, mode=0o600)
        except FileExistsError:
            pass
        sync_path(self._bootstrap_marker)
        sync_path(self.root)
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
        self._sync_install()

    def _sync_install(self):
        sync_path(self.root)
        try:
            self._bootstrap_marker.unlink()
        except FileNotFoundError:
            return
        sync_path(self.root)

    @contextmanager
    def _create(self, *, lock_timeout, exclusive_blobs, settle_write, rpc_deadline):
        self._bootstrap_lock.parent.mkdir(parents=True, exist_ok=True)
        with self._bootstrap_lock.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self._exists():
                with self._existing(
                    write=True, lock_timeout=lock_timeout, exclusive_blobs=exclusive_blobs,
                    settle_write=settle_write, rpc_deadline=rpc_deadline,
                ) as db:
                    yield db
                return
            self._check_missing()
            # An existing destination may be a mount, so stage on its own
            # filesystem. A missing destination is created only on success.
            parent = self.root if self.root.is_dir() else self.root.parent
            parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=STORE_STAGING_PREFIX, dir=parent) as directory:
                staged = Path(directory)
                path = staged / self.path.name
                with closing(self._connect(
                    path, write=True, create=True, lock_timeout=lock_timeout,
                    exclusive_blobs=exclusive_blobs, rpc_deadline=rpc_deadline,
                )) as db:
                    # The owner's staged commit closes the native handle before
                    # replying. Keep the file guards through local publication.
                    with db:
                        _initialize(db)
                        yield db
                    if any(_file_identity(wal) is not None for wal in wal_paths(path)):
                        raise Error("invalid_store", "The staged DuckDB Store still has a WAL.")
                    sync_path(path)
                    (staged / "blobs").mkdir(exist_ok=True)
                    self._install(staged)

    @contextmanager
    def transaction(
        self, write=False, *, create=False, lock_timeout=_LOCK_TIMEOUT, exclusive_blobs=False,
        settle_write=False, rpc_deadline=None,
    ):
        """Yield a row-based connection and commit only on a clean exit."""
        if write and self.read_only:
            raise invalid("The store was opened read-only.")
        if create and not write:
            raise ValueError("Store creation requires a write transaction.")
        publishing = False
        try:
            options = {
                "lock_timeout": lock_timeout, "exclusive_blobs": exclusive_blobs,
                "settle_write": settle_write, "rpc_deadline": rpc_deadline,
            }
            if self._exists():
                transaction = self._existing(write=write, **options)
            elif create:
                transaction = self._create(**options)
            else:
                self._check_missing()
                if not self._exists():
                    raise Error("not_found", "The store DuckDB database does not exist.")
                transaction = self._existing(write=write, **options)
            with transaction as db:
                yield db
                publishing = write
        except (Error, manager.DatabaseError, OSError) as error:
            if isinstance(error, Error):
                if not publishing:
                    raise
                code, detail = error.code, error.detail
            elif isinstance(error, manager.IntegrityError):
                code, detail = "invalid_request", f"The record violates a store constraint ({error})."
            else:
                code, detail = "invalid_store", f"The store transaction could not be completed ({error})."
            kind = PublicationError if publishing else Error
            raise kind(code, detail) from error

    def sync_publication(self):
        """Finish synchronization before replaying a recorded write result."""
        sync_path(self.path)
        for path in self._wals:
            try:
                sync_path(path)
            except FileNotFoundError:
                pass  # A concurrent owner's checkpoint may already have absorbed it.
        sync_path(self.blobs)
        self._sync_install()

    def observe(self, *, recover=False, lock_timeout=_LOCK_TIMEOUT, settle_write=False, rpc_deadline=None):
        """Read a snapshot. The owner includes committed WAL records in the snapshot."""
        return self.transaction(lock_timeout=lock_timeout, settle_write=settle_write, rpc_deadline=rpc_deadline)

    def _checkpoint(self, *, require_inactive):
        if self.read_only:
            raise invalid("The store was opened read-only.")
        try:
            if not self._exists():
                self._check_missing()
                if not self._exists():
                    raise Error("not_found", "The store DuckDB database does not exist.")
            identity = self._check_existing()
            manager.checkpoint(self.root, self.path, expected_identity=identity, require_inactive=require_inactive)
            if self._bootstrap_marker.is_file():
                self._sync_install()
        except (manager.DatabaseError, OSError) as error:
            raise Error("invalid_store", f"The store checkpoint could not be completed ({error}).") from error

    def checkpoint(self):
        """Checkpoint and release the owner for a controlled Store file copy."""
        self._checkpoint(require_inactive=False)

    def quiesce(self):
        """Checkpoint an inactive Store and release its owner."""
        self._checkpoint(require_inactive=True)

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
        """Recheck retention and drain snapshots before unlinking a released blob."""
        digest_text(digest, "blob digest")
        with self.transaction(write=True, exclusive_blobs=True) as db:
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
