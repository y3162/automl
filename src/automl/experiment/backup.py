"""Publish and restore quiescent stores with externally checkable backup points."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from automl.paths import sync_path

from .errors import ExperimentError
from .replay import _source_entries
from .store import ACTIVE, Store, _APPLICATION_ID, _STORE_VERSION, _now


_MANIFEST = "backup.json"
_READER = "reader.zip"
_MANIFEST_VERSION = 1
_POINT = re.compile(r"BP[0-9a-f]{32}\Z")


def _invalid(message, **details):
    return ExperimentError("invalid_backup", message, **details)


def _file_identity(path):
    with path.open("rb") as file:
        return {"size": os.fstat(file.fileno()).st_size,
                "sha256": hashlib.file_digest(file, "sha256").hexdigest()}


def _store_files(root):
    files = {}
    if not root.is_dir():
        raise _invalid("Canonical store directory does not exist", root=str(root))

    def unreadable(exc):
        raise _invalid("Cannot enumerate canonical store", root=str(root), path=exc.filename) from exc

    for directory, children, names in os.walk(root, onerror=unreadable):
        directory = Path(directory)
        for child in children:
            if (directory / child).is_symlink():
                raise _invalid("Symbolic link in canonical store", path=str(directory / child))
        for name in names:
            path = directory / name
            if path.is_symlink() or not path.is_file():
                raise _invalid("Expected a regular canonical store file", path=str(path))
            files[path.relative_to(root).as_posix()] = path
    return files


def _database_paths(root):
    """History and registered catalog databases can be copied as logical SQLite files."""
    paths = {"history.sqlite3"}
    for receipt in (root / "dataset_catalogs").glob("*.json"):
        try:
            path = json.loads(receipt.read_bytes())["path"]
            relative = Path(path)
            if (relative.as_posix() != path or relative.is_absolute() or ".." in relative.parts
                    or len(relative.parts) < 2 or relative.parts[0] != "datasets"):
                raise ValueError("Invalid managed catalog path")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise _invalid("Cannot identify managed catalog database", receipt=receipt.name) from exc
        paths.add(path)
    return sorted(paths)


def _inventory(files):
    return {relative: _file_identity(path) for relative, path in sorted(files.items())}


def _backup_files(files, databases):
    excluded = {".preparing/lock", ".sources.lock", *(name + "-shm" for name in databases)}
    return {name: path for name, path in files.items() if name not in excluded
            and not re.fullmatch(r"dataset_catalogs/[a-f0-9]{64}\.lock", name)}


def _check_inventory(actual, expected):
    missing = sorted(expected.keys() - actual.keys())
    unexpected = sorted(actual.keys() - expected.keys())
    changed = sorted(name for name in actual.keys() & expected.keys() if actual[name] != expected[name])
    if missing or unexpected or changed:
        raise _invalid("Canonical store files disagree with the backup record",
                       missing=missing, unexpected=unexpected, changed=changed)


def _copy_files(files, target):
    target.mkdir(mode=0o700)
    for relative, source in sorted(files.items()):
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)


def _sqlite_snapshot(path):
    # WAL content is already alongside the private copy. SQLite opens its
    # normal logical view and folds it into the main file before publication.
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, isolation_level=None)) as db:
        if db.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise _invalid("Cannot make a standalone SQLite snapshot", path=str(path))
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise _invalid("SQLite integrity check failed", path=str(path))


def _coverage(store, *, require_quiescent=False):
    with store.transaction() as db:
        application, version = tuple(db.execute("SELECT application_id,user_version "
                                                "FROM pragma_application_id,pragma_user_version").fetchone())
        project = db.execute("SELECT project_id FROM store_identity WHERE singleton=1").fetchone()[0]
        runs = [dict(row) for row in db.execute("SELECT id,status,revision FROM runs ORDER BY id")]
        if require_quiescent:
            active = [run["id"] for run in runs if run["status"] in ACTIVE]
            if active:
                raise ExperimentError("store_busy", "Backup requires a quiescent store", active_runs=active)
        return {
            "project_id": project,
            "store_format": {"application_id": application, "user_version": version},
            "history_head": store._project_head(db),
            "runs": runs,
            "artifacts": [dict(row) for row in db.execute(
                "SELECT id, run_id, kind, checkpoint_state FROM artifacts ORDER BY id"
            )],
        }


def _reader_archive(path):
    # Preserve the executing Reader. The Git revision identifies its base;
    # the ZIP identity also covers local code modifications and installations.
    src = Path(__file__).resolve().parents[2]
    checkout = src.parent
    revision = None
    if (checkout / "pyproject.toml").is_file():
        try:
            revision = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                      capture_output=True, check=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("automl", "corpora", "examples", "methods"):
            if (src / name).is_dir():
                for relative, file in _source_entries(src / name, Path("src") / name, set()):
                    archive.write(file, relative.as_posix())
        for name in ("pyproject.toml", "README.md"):
            if (checkout / name).is_file():
                archive.write(checkout / name, name)
    identity = _file_identity(path)
    return {"archive": _READER, "revision": revision or "sha256:" + identity["sha256"],
            "python": ".".join(map(str, sys.version_info[:3])), **identity}


def _target(path):
    path = Path(path)
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ExperimentError("invalid_request", "Expected a new or empty destination", path=str(path))
    return path.resolve()


def _separate(source, target):
    if any((source.is_relative_to(target), target.is_relative_to(source))):
        raise ExperimentError("invalid_request", "Source and destination must be separate directories",
                              source=str(source), destination=str(target))


def _publish(staged, destination):
    for directory, _, names in os.walk(staged, topdown=False):
        for name in names:
            sync_path(Path(directory) / name)
        sync_path(directory)
    _target(destination)
    os.replace(staged, destination)
    sync_path(destination.parent)


def backup(experiment, destination, *, quiescent=False):
    """Copy a stopped store and publish its paired manifest and compatible Reader."""
    if quiescent is not True:
        raise ExperimentError("invalid_request", "Confirm that all canonical writers are stopped")
    source = experiment.root
    target = _target(destination)
    _separate(source, target)
    first_coverage = _coverage(experiment.store, require_quiescent=True)
    raw_files = _store_files(source)
    databases = _database_paths(source)
    # The WAL is required while copying. SQLite reconstructs shared-memory
    # coordination independently of the data and readers can modify it.
    files = _backup_files(raw_files, databases)
    inventory = _inventory(files)
    report = experiment.verify()
    if report["issues"] or report.get("pending_deletions"):
        raise ExperimentError("invalid_store", "Cannot back up a store requiring consistency work", report=report)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".automl-backup-", dir=target.parent) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir(mode=0o700)
        copied = staged / "store"
        _copy_files(files, copied)
        _check_inventory(_inventory(_store_files(copied)), inventory)
        for name in databases:
            _sqlite_snapshot(copied / name)
        copied_coverage = _coverage(Store(copied, read_only=True))
        if copied_coverage != first_coverage or first_coverage != _coverage(experiment.store, require_quiescent=True):
            raise _invalid("Canonical history changed while taking the backup")
        _check_inventory(_inventory(_backup_files(_store_files(source), databases)), inventory)
        manifest = {
            "manifest_version": _MANIFEST_VERSION, "backup_point": "BP" + uuid4().hex,
            "created_at": _now(), **copied_coverage,
            "reader": _reader_archive(staged / _READER),
            "files": _inventory(_store_files(copied)),
        }
        (staged / _MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
        _publish(staged, target)
    return manifest


def _read_manifest(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise _invalid("Cannot read backup manifest", path=str(path)) from exc


def _manifest(bundle):
    data = _read_manifest(bundle / _MANIFEST)
    try:
        version = data["manifest_version"]
        point = data["backup_point"]
        store_format = data["store_format"]
        reader = data["reader"]
        if (type(version) is not int or version != _MANIFEST_VERSION or not _POINT.fullmatch(point)
                or any(type(store_format[key]) is not int for key in ("application_id", "user_version"))
                or not isinstance(data["project_id"], str) or not data["project_id"]
                or not isinstance(data["history_head"], dict)
                or not all(isinstance(data[key], list) for key in ("runs", "artifacts"))
                or not isinstance(data["files"], dict) or "history.sqlite3" not in data["files"]
                or reader["archive"] != _READER or not reader["revision"]):
            raise ValueError("Invalid manifest values")
    except (KeyError, TypeError, ValueError) as exc:
        raise _invalid("Incomplete or unsupported backup manifest", path=str(bundle / _MANIFEST)) from exc
    return data


def _expect(bundle, manifest, expected):
    if expected is None:
        return False
    if isinstance(expected, os.PathLike):
        path = Path(expected)
        paired = bundle / _MANIFEST
        if (path.absolute().is_relative_to(bundle) or path.resolve().is_relative_to(bundle)
                or path.is_file() and path.samefile(paired)):
            raise ExperimentError("invalid_request", "Expected manifest must be independent of the selected bundle",
                                  path=str(path))
        expected = _read_manifest(path)
        if not isinstance(expected, dict):
            raise _invalid("Expected backup manifest must be an object")
    if isinstance(expected, Mapping):
        matches = manifest == expected
        point = expected.get("backup_point")
    else:
        if not isinstance(expected, str) or not _POINT.fullmatch(expected):
            raise ExperimentError("invalid_request", "Expected a concrete backup point ID")
        matches = manifest["backup_point"] == expected
        point = expected
    if not matches:
        raise ExperimentError("backup_point_mismatch", "Backup differs from the requested point",
                              expected=point, actual=manifest["backup_point"])
    return True


def _check_store(root, manifest):
    if root.is_symlink():
        raise _invalid("Canonical backup directory must be local to the bundle", path=str(root))
    _check_inventory(_inventory(_store_files(root)), manifest["files"])
    db_path = root / "history.sqlite3"
    try:
        with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as db:
            application, version = db.execute("SELECT application_id,user_version "
                                              "FROM pragma_application_id,pragma_user_version").fetchone()
            if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise _invalid("SQLite integrity check failed", path=str(db_path))
    except sqlite3.DatabaseError as exc:
        raise _invalid("Cannot read backed-up history database", path=str(db_path)) from exc
    if manifest["store_format"] != {"application_id": application, "user_version": version}:
        raise _invalid("Backup database format disagrees with its manifest", path=str(db_path))
    if (application, version) != (_APPLICATION_ID, _STORE_VERSION):
        return False
    store = Store(root, read_only=True)
    if any(manifest[key] != value for key, value in _coverage(store).items()):
        raise _invalid("Backup history coverage disagrees with its manifest")
    report = store.verify()
    if report["issues"] or report.get("pending_deletions"):
        raise _invalid("Backed-up history or artifacts are inconsistent", report=report)
    return True


def check_backup(bundle, *, expected=None):
    """Check paired file bytes, history and artifacts without running saved source."""
    bundle = Path(bundle).resolve()
    manifest = _manifest(bundle)
    confirmed = _expect(bundle, manifest, expected)
    reader = bundle / _READER
    if (reader.is_symlink() or not reader.is_file()
            or any(manifest["reader"].get(key) != value for key, value in _file_identity(reader).items())):
        raise _invalid("Compatible Reader archive disagrees with its manifest", path=str(reader))
    supported = _check_store(bundle / "store", manifest)
    return {"manifest": manifest, "expected_point_confirmed": confirmed, "reader_supported": supported,
            "internal_consistency": "verified" if supported else "requires_compatible_reader"}


def restore_backup(bundle, destination, *, expected=None):
    """Verify before writing and atomically install into a new or empty destination."""
    bundle = Path(bundle).resolve()
    result = check_backup(bundle, expected=expected)
    manifest = result["manifest"]
    if not result["reader_supported"]:
        raise ExperimentError("unsupported_store", "Use the Reader associated with this backup",
                              store_format=manifest["store_format"], reader=manifest["reader"])
    target = _target(destination)
    _separate(bundle, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".automl-restore-", dir=target.parent) as temporary:
        staged = Path(temporary) / "store"
        _copy_files(_store_files(bundle / "store"), staged)
        _check_store(staged, manifest)
        _publish(staged, target)
    return {**result, "root": str(target)}
