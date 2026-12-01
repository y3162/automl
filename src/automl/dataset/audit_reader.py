"""Run one catalog reader with the saved project's import paths."""

import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def read_versions(reference, store, snapshot=None):
    module, dot, name = reference.rpartition(".")
    if not dot or not all(part.isidentifier() for part in reference.split(".")):
        raise ValueError(f"Invalid saved catalog reader: {reference!r}")
    spec = importlib.util.find_spec(module)
    if spec is None or not spec.has_location or not Path(spec.origin).resolve().is_relative_to(Path.cwd()):
        raise ImportError(f"{module!r} is absent from the saved project source")
    reader = getattr(importlib.import_module(module), name)
    if not callable(reader):
        raise ValueError(f"Catalog reader is not callable: {reference}")
    if snapshot is None:  # Validate the binding before creating a new catalog.
        return []

    # serialize() includes all visible pages, including WAL and uncommitted rows.
    # This private image has no concurrent writer or journal to replay.
    uri = Path(snapshot).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        return list(reader(Path(store), db).keys())


if __name__ == "__main__":
    reference, store, reply, *snapshot = sys.argv[1:]
    try:
        versions = read_versions(reference, store, *snapshot)
        Path(reply).write_text(json.dumps(versions), encoding="utf-8")
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
