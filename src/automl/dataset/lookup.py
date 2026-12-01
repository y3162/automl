"""SQLite lookup snapshots for immutable dataset versions."""

import logging
import os
import sqlite3
import stat
import weakref
from contextlib import contextmanager
from hashlib import file_digest

from .catalog import connect


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class VerifiedFile:
    """Recheck the retained bytes whenever the file identity changes."""

    def __init__(self, path, digest, description):
        self.path = path
        self.digest = digest
        self.description = description
        self._verified = None

    @contextmanager
    def open(self):
        with self.path.open("rb") as stream:
            stamp = _stamp(os.fstat(stream.fileno()))
            if self._verified != stamp:
                if file_digest(stream, "sha256").hexdigest() != self.digest:
                    raise ValueError(f"{self.description} checksum mismatch: {self.digest}")
                self.check(stream, stamp)
                self._verified = stamp
                stream.seek(0)
            yield stream, stamp
            self.check(stream, stamp)

    def check(self, stream, stamp):
        if _stamp(os.fstat(stream.fileno())) != stamp or _stamp(self.path.stat()) != stamp:
            raise ValueError(f"{self.description} changed during read: {self.digest}")


class IndexSnapshot:
    """One version owns this SQLite connection. Only its construction writes to it."""

    def __init__(self):
        # Sample queries can run in different threads. Each cursor has its own statement.
        self.db = sqlite3.connect(":memory:", check_same_thread=False, cached_statements=0)
        self.close = weakref.finalize(self, self.db.close)

    def seal(self):
        self.db.execute("PRAGMA query_only=ON")
        return self


def _backup(source, destination):
    def check_lock(status, remaining, total):
        # Connection.backup otherwise retries BUSY/LOCKED indefinitely.
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise TimeoutError("Dataset lookup index is locked during SQLite backup")

    source.backup(destination, progress=check_lock)


def _matches(db, schema, matches_rows):
    statements = {sql for (sql,) in db.execute("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL")}
    return (statements == set(schema) and db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            and matches_rows(db))


def _linked_file(path):
    # Opening the database can also open, truncate or unlink an SQLite sidecar.
    for suffix in ("", "-wal", "-shm", "-journal"):
        part = path.with_name(path.name + suffix)
        try:
            entry = part.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
            return part
    return None


def open_index(path, schema, matches_rows, populate):
    """Validate and query the same private image, including committed WAL contents."""
    if path.is_file() and _linked_file(path) is None:
        snapshot = IndexSnapshot()
        try:
            with connect(path, read_only=True) as disk:
                disk.execute("PRAGMA busy_timeout=1000")
                _backup(disk, snapshot.db)
            if _matches(snapshot.db, schema, matches_rows):
                return snapshot.seal()
        except (sqlite3.DatabaseError, ValueError, TypeError):
            # The cache is expendable. Rebuild from the separately verified input below.
            pass
        snapshot.close()

    snapshot = IndexSnapshot()
    with snapshot.db as db:
        for statement in schema:
            db.execute(statement)
        populate(db)
    if not _matches(db, schema, matches_rows):
        raise ValueError(f"Rebuilt dataset lookup index disagrees with its registered version: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if linked := _linked_file(path):
        logging.getLogger(__name__).warning("Using verified in-memory lookup; linked or non-regular file at %s", linked)
        return snapshot.seal()
    with connect(path) as disk:
        disk.execute("PRAGMA busy_timeout=1000")
        try:
            # SQLite owns the write transaction, file locks, and any existing WAL.
            _backup(db, disk)
        except sqlite3.DatabaseError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xff
            if code not in (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_CORRUPT):
                raise
            # SQLite cannot repair the physical file. Keep the verified private index.
            # Replacing a file by name here would share another connection's sidecars.
            logging.getLogger(__name__).warning("Using verified in-memory lookup; could not repair %s: %s", path, exc)
    return snapshot.seal()
