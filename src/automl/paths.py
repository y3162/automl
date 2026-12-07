"""Project work areas and links to external data."""

import os
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path


STORE_STAGING_PREFIX = ".automl-store-staging-"


def work_directory(store: Path, *, fallback: Path) -> Path:
    """Map store/<case> to work/<case>, keeping each caller's custom-root layout."""
    for parent in (store, *store.parents):
        if parent.name == "store":
            return parent.parent / "work" / store.relative_to(parent)
    return fallback


def store_path_digest(store: Path | str) -> str:
    """Identify a Store location independently of how its path was spelled."""
    return sha256(os.fsencode(Path(store).resolve())).hexdigest()


def store_work_directory(store: Path | str) -> Path:
    """Find the work area for a normalized Store path without creating it."""
    store = Path(store).resolve()
    digest = store_path_digest(store)
    base = next(
        (parent.parent / "work" for parent in (store, *store.parents) if parent.name == "store"),
        store.parent / "work",
    )
    directory = base / ".stores" / digest
    if directory.resolve().is_relative_to(store):
        return store.parent / f".automl-work-{digest}"
    return directory


@contextmanager
def installed_corpus_link(link: Path, source: Path):
    """Point link at the verified source while its caller commits the index under lock."""
    previous = link.readlink() if link.is_symlink() else None
    if previous is None and link.exists():
        raise ValueError(f"Expected a symlink at {link}, found an existing local file or directory")
    if previous == source:
        yield
        return

    link.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=link.parent) as directory:
        staged = Path(directory) / "next"
        backup = Path(directory) / "previous"
        staged.symlink_to(source, target_is_directory=True)
        if previous is not None:
            backup.symlink_to(previous, target_is_directory=True)
        os.replace(staged, link)
        try:
            yield
        except BaseException:
            if previous is None:
                link.unlink()
            else:
                os.replace(backup, link)
            raise


def sync_path(path):
    """Flush a regular file or directory entry on the local filesystem."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def corpus_lock(directory, name, *, exclusive=False):
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f".{name}.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        marker = directory / f".{name}.incomplete"
        if not exclusive and marker.exists():
            raise ValueError(f"Incomplete {name} publication. Rebuild with setup-data")
        yield marker


@contextmanager
def publishing_corpus(marker):
    # This intent survives process exit, database rollback, and a failed check.
    marker.touch()
    sync_path(marker)
    sync_path(marker.parent)
    yield
    marker.unlink()
    sync_path(marker.parent)
