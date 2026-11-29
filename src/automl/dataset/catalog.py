"""Fixed dataset versions and appendable generated-sample registrations."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sqlite3
import shutil
from tempfile import NamedTemporaryFile

from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from automl.dataset import Dataset
from automl.paths import sync_path


def json_bytes(value: Any) -> bytes:
    """Existing catalog hashes cover sorted-key UTF-8 JSON followed by one newline."""
    def array_value(item):
        if isinstance(item, (np.ndarray, np.generic)):
            return item.tolist()
        raise TypeError(f"{type(item).__name__} is not a catalog JSON value")

    return (json.dumps(value, sort_keys=True, allow_nan=False, default=array_value) + "\n").encode()


def store_path(root: Path) -> Path:
    return Path(os.environ.get("AUTOML_STORE", root / "data" / "store"))


@contextmanager
def connect(path: Path, *, read_only: bool = False):
    location = f"{path.absolute().as_uri()}?mode=ro" if read_only else path
    db = sqlite3.connect(location, uri=read_only, timeout=30)
    try:
        with db:
            yield db
    finally:
        db.close()


def check_digest(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256 digest")


def _check_request(request_id: str) -> None:
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("a nonempty request ID is required")


def retain_blob(store, version, source, *, staging_directory=None):
    """Keep the exact bytes behind an existing content address, including on retries."""
    check_digest(version)
    directory = store / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / version
    if not target.exists():
        prefix = f".{staging_directory.name}-" if staging_directory else "tmp"
        with NamedTemporaryFile(dir=directory, prefix=prefix, delete=False) as stream:
            staging = Path(stream.name)
            try:
                with source.open("rb") as original:
                    shutil.copyfileobj(original, stream)
                stream.flush()
                stream.seek(0)
                if hashlib.file_digest(stream, "sha256").hexdigest() != version:
                    raise ValueError(f"Dataset input changed during registration: {source}")
                os.fsync(stream.fileno())
                os.replace(staging, target)
            finally:
                staging.unlink(missing_ok=True)
    else:
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != version:
                raise ValueError(f"Stored input does not match its SHA-256: {version}")
            os.fsync(stream.fileno())
    sync_path(directory)
    return target


def _registration_digest(sample, registration, recipe):
    return hashlib.sha256(b"\0".join((sample.encode(), registration, recipe))).hexdigest()


class CatalogDataset(Dataset):
    """Fixed version requests and immutable registrations in store/datasets/.

    catalog_reader names a lightweight audit function taking (store, connection).
    It returns registered version IDs, optionally with their sample membership.
    """

    catalog_reader: str

    def __init__(self, catalog: Path, version: str) -> None:
        self.catalog = catalog
        self.version = version
        self.register_catalog(catalog)
        catalog.parent.mkdir(parents=True, exist_ok=True)
        with connect(catalog) as db:
            existing = db.execute("SELECT 1 FROM sqlite_master WHERE name='catalog_receipts'").fetchone()
            db.executescript("""
                CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY, version TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS catalog_receipts (
                    kind TEXT, key TEXT, digest TEXT, PRIMARY KEY (kind, key)
                );
                CREATE TABLE IF NOT EXISTS generated (
                    request TEXT PRIMARY KEY, id TEXT UNIQUE,
                    registration BLOB, recipe BLOB, error TEXT
                );
            """)
            if not existing:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
                    db.execute("INSERT OR IGNORE INTO catalog_receipts SELECT 'version',id,NULL FROM versions")
                db.execute("INSERT OR IGNORE INTO catalog_receipts SELECT 'request',id,version FROM requests")
                for request, sample, payload, recipe in db.execute(
                        "SELECT request,id,registration,recipe FROM generated WHERE id IS NOT NULL"):
                    self._record_registration(db, request, sample, payload, recipe)

    @classmethod
    def register_catalog(cls, catalog):
        # The receipt also detects removal of a whole catalog never used by a run.
        directory = next((p for p in catalog.parents if p.name == "datasets"), None)
        if directory is None:
            raise ValueError("Managed catalogs belong under store/datasets")
        store = directory.parent
        relative = catalog.relative_to(store).as_posix()
        inventory = store / "dataset_catalogs"
        inventory.mkdir(parents=True, exist_ok=True)
        target = inventory / (hashlib.sha256(relative.encode()).hexdigest() + ".json")
        receipt = json_bytes({"path": relative, "reader": cls.catalog_reader})
        if target.exists():
            if target.read_bytes() != receipt:
                raise ValueError(f"Conflicting catalog registration for {relative}")
        else:
            with NamedTemporaryFile(dir=inventory, delete=False) as stream:
                stream.write(receipt)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(stream.name, target)
            sync_path(inventory)

    def register_fixed(self, schema="id TEXT PRIMARY KEY", *metadata):
        """Preserve the Dataset's original version key and metadata representation."""
        values = (self.version, *metadata)
        with connect(self.catalog) as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
                db.execute(f"CREATE TABLE versions ({schema})")
                if not metadata:
                    # The first audio catalog format kept its version IDs in request receipts.
                    db.execute("INSERT OR IGNORE INTO versions SELECT DISTINCT version FROM requests")
                    db.execute("INSERT OR IGNORE INTO catalog_receipts SELECT 'version',id,NULL FROM versions")
            db.execute(f"INSERT OR IGNORE INTO versions VALUES ({','.join('?' for _ in values)})", values)
            db.execute("INSERT OR IGNORE INTO catalog_receipts VALUES ('version',?,NULL)", (self.version,))

    @staticmethod
    def _record_registration(db, request, sample, registration, recipe):
        db.execute("INSERT OR REPLACE INTO catalog_receipts VALUES ('generated',?,?)",
                   (request, _registration_digest(sample, registration, recipe)))

    def create_version(self, request_id: str) -> str:
        _check_request(request_id)
        with connect(self.catalog) as db:
            db.execute("INSERT OR IGNORE INTO requests VALUES (?, ?)", (request_id, self.version))
            version = db.execute("SELECT version FROM requests WHERE id=?", (request_id,)).fetchone()[0]
            db.execute("INSERT OR IGNORE INTO catalog_receipts VALUES ('request',?,?)", (request_id, version))
            return version

    def _check_recipe(self, recipe, content):
        """Datasets may impose additional recipe and comparison contracts."""

    def register_generated(self, request_id: str, *, recipe: Any = None, content: Any = None) -> str:
        _check_request(request_id)
        # Persist the pending request before validation so an interrupted caller may retry it.
        with connect(self.catalog) as db:
            db.execute("INSERT OR IGNORE INTO generated (request) VALUES (?)", (request_id,))
        with connect(self.catalog) as db:
            db.execute("BEGIN IMMEDIATE")
            sample_id, saved = db.execute(
                "SELECT id, registration FROM generated WHERE request=?", (request_id,)
            ).fetchone()
            try:
                payload = json_bytes({"recipe": recipe, "content": content})
                if sample_id is not None:
                    if payload != saved:
                        raise ValueError(f"registration {request_id} has different content")
                    return sample_id
                if recipe is None and content is None:
                    raise ValueError("registration needs a recipe or content")
                if recipe is not None:
                    self._check_recipe(recipe, content)
            except (TypeError, ValueError, OSError) as exc:
                if sample_id is None:
                    db.execute("UPDATE generated SET error=? WHERE request=?", (str(exc), request_id))
                    db.commit()
                raise
            sample_id = uuid4().hex
            db.execute(
                "UPDATE generated SET id=?, registration=?, recipe=?, error=NULL WHERE request=?",
                (sample_id, payload, json_bytes(recipe), request_id),
            )
            self._record_registration(db, request_id, sample_id, payload, json_bytes(recipe))
            return sample_id

    def registration_status(self, request_id: str) -> dict:
        with connect(self.catalog) as db:
            row = db.execute("SELECT id, error FROM generated WHERE request=?", (request_id,)).fetchone()
        if row is None:
            return {"status": "unknown"}
        if row[0] is not None:
            return {"status": "succeeded", "sample_id": row[0]}
        if row[1] is not None:
            return {"status": "failed", "reason": row[1]}
        return {"status": "pending"}

    def get_generated(self, sample_id: str) -> dict:
        with connect(self.catalog) as db:
            row = db.execute("SELECT registration, recipe FROM generated WHERE id=?", (sample_id,)).fetchone()
        if row is None:
            raise KeyError(sample_id)
        return {"recipe": json.loads(row[1]), "content": json.loads(row[0])["content"]}

def matches_json(saved, regenerated):
    """Compare JSON content under the original serialization, or its recorded digest."""
    actual = json_bytes(regenerated)
    if saved["content"] is not None:
        return actual == json_bytes(saved["content"])
    recipe = saved["recipe"]
    expected = recipe.get("expected_sha256") if isinstance(recipe, dict) else None
    if expected is None:
        raise ValueError("Generated sample has no comparison reference")
    return hashlib.sha256(actual).hexdigest() == expected


# Readers for catalogs created before registration receipts were introduced.
_LEGACY = {
    "datasets/xor/csv.sqlite3": ("examples.xor.components.data.CsvDataset", "examples.xor.components.data.audit_csv"),
    "datasets/xor/inline.sqlite3": ("examples.xor.components.data.InlineDataset", "examples.xor.components.data.audit_inline"),
    "datasets/mnist/catalog.sqlite3": ("examples.mnist.data.MnistDataset", "examples.mnist.data.audit_catalog"),
    "datasets/asr_guided_se/catalog.sqlite3": ("methods.asr_guided_se.v1.data.VoiceBankPairs",
                                               "methods.asr_guided_se.v1.catalog.audit_catalog"),
}


def verify_catalogs(store, runs):

    readers = {}
    expected = {}
    issues = []
    for path, (implementation, reader) in _LEGACY.items():
        if (store / path).exists():
            readers[path] = reader
        for run in runs:
            for name, version in run.get("dataset_versions", {}).items():
                if run["config"].get("components", {}).get(name, {}).get("implementation") == implementation:
                    readers[path] = reader
                    expected.setdefault(path, set()).add(version)
    for entry in (store / "dataset_catalogs").glob("*.json"):
        try:
            receipt = json.loads(entry.read_bytes())
            path = receipt["path"]
            if not (store / path).resolve().is_relative_to(store / "datasets"):
                raise ValueError("Invalid managed catalog path")
            if hashlib.sha256(path.encode()).hexdigest() != entry.stem:
                raise ValueError("Catalog registration path mismatch")
            readers[path] = receipt["reader"]
        except (ValueError, OSError, KeyError, TypeError) as exc:
            issues.append({"item": "dataset_catalog", "path": str(entry), "reason": str(exc)})
    for path, reader in readers.items():
        try:
            module, _, name = reader.rpartition(".")
            audit = getattr(importlib.import_module(module), name)
            with connect(store / path, read_only=True) as db:
                db.execute("BEGIN")
                if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("Catalog failed SQLite integrity check")
                versions = audit(store, db)
                required = expected.get(path, set()) | {v for (v,) in db.execute("SELECT version FROM requests")}
                if missing := required - versions.keys():
                    raise ValueError(f"Unknown dataset version(s): {sorted(missing)}")
                for request, sample, payload, recipe, error in db.execute("SELECT * FROM generated"):
                    _check_request(request)
                    if sample is None and payload is None and recipe is None:
                        continue
                    original, saved = json.loads(payload), json.loads(recipe)
                    if not sample or error or ("content" not in original or "recipe" not in original):
                        raise ValueError(f"Incomplete registration: {request}")
                    if original["recipe"] is not None and json_bytes(original["recipe"]) != json_bytes(saved):
                        raise ValueError(f"Registration recipe disagrees: {request}")
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='catalog_receipts'").fetchone():
                    for kind, key, digest in db.execute("SELECT kind,key,digest FROM catalog_receipts"):
                        if kind == "version" and key in versions:
                            continue
                        if kind == "request" and db.execute("SELECT 1 FROM requests WHERE id=? AND version=?",
                                                            (key, digest)).fetchone():
                            continue
                        if kind == "generated":
                            row = db.execute("SELECT id,registration,recipe FROM generated WHERE request=?",
                                             (key,)).fetchone()
                            if row and _registration_digest(*row) == digest:
                                continue
                        raise ValueError(f"Missing or changed catalog registration: {kind}/{key}")
        except Exception as exc:
            issues.append({"item": "dataset_catalog", "path": path, "reason": str(exc)})
    return len(readers), issues
