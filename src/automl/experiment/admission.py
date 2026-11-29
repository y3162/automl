"""Own unpublished run directories until SQLite has decided their visibility."""

import fcntl
import logging
import shutil
import sqlite3
from contextlib import contextmanager
from uuid import uuid4

from automl.paths import sync_path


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
                _collect(store, marker)
        fcntl.flock(lock, fcntl.LOCK_SH)
        run = "R" + uuid4().hex
        marker = registry / run
        marker.touch(exist_ok=False)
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
