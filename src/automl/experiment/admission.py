"""Own unpublished run directories until SQLite has decided their visibility."""

import fcntl
import logging
import os
import re
import shutil
import sqlite3
import stat
from contextlib import contextmanager
from uuid import uuid4

from automl.paths import sync_path


def _owner_record(identity):
    # A copied marker does not represent the lock held by the original owner.
    return f"automl prepare lock 1 {identity.st_dev} {identity.st_ino}\n".encode("ascii")


def prepare_owner(store, user):
    """Return the state of a one-use lock held before pinning and until reading ends."""
    match = re.fullmatch(r"prepare:(R[0-9a-f]{32})", user)
    if match is None:
        return "unknown"
    marker = store.root / ".preparing" / match[1]
    try:
        fd = os.open(marker, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            identity = os.fstat(fd)
            expected = _owner_record(identity)
            if not stat.S_ISREG(identity.st_mode) or os.read(fd, len(expected) + 1) != expected:
                return "unknown"
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return "finished" if os.path.samestat(identity, marker.stat(follow_symlinks=False)) else "unknown"
        finally:
            os.close(fd)
    except BlockingIOError:
        return "live"
    except OSError:
        return "unknown"


def _collect(store, marker):
    with store.transaction(write=True) as db:
        store.artifacts.release(db, "prepare:" + marker.name)
        accepted = db.execute("SELECT 1 FROM runs WHERE id=?", (marker.name,)).fetchone()
    directory = store.root / "runs" / marker.name
    if not accepted and directory.exists():
        shutil.rmtree(directory)
    for public in (store.root / "sources", store.root / "inputs"):
        for temporary in public.glob(f".{marker.name}-*"):
            temporary.unlink(missing_ok=True)
    marker.unlink(missing_ok=True)


@contextmanager
def prepare_run(store):
    registry = store.root / ".preparing"
    registry.mkdir(exist_ok=True)
    sync_path(store.root)
    with (registry / "lock").open("a+") as lock:
        # Sweep only owned directories and only when no submitter is preparing.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            for marker in registry.glob("R" + "[0-9a-f]" * 32):
                if prepare_owner(store, "prepare:" + marker.name) == "finished":
                    _collect(store, marker)
        fcntl.flock(lock, fcntl.LOCK_SH)
        run = "R" + uuid4().hex
        marker = registry / run
        with marker.open("xb") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            owner.write(_owner_record(os.fstat(owner.fileno())))
            owner.flush()
            os.fsync(owner.fileno())
            sync_path(registry)
            try:
                directory = store.root / "runs" / run
                directory.mkdir(parents=True)
                yield run, directory
            finally:
                # A fresh read also resolves an unknown commit outcome. If this
                # read fails, leave the marker and files for a later collection.
                try:
                    _collect(store, marker)
                except (OSError, sqlite3.Error) as exc:
                    logging.getLogger(__name__).warning("Deferred cleanup of prepared run %s: %s", run, exc)
