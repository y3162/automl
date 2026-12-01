"""Fixed dataset versions and appendable generated-sample registrations."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, NamedTuple
from uuid import uuid4

import numpy as np

from automl.dataset import Dataset
from automl.paths import sync_path
from automl.transform import component_references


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
def connect(path: Path, *, read_only: bool = False, create: bool = True):
    uri = read_only or not create
    mode = "ro" if read_only else "rw"
    location = f"{Path(path).absolute().as_uri()}?mode={mode}" if uri else path
    db = sqlite3.connect(location, uri=uri, timeout=30)
    try:
        db.execute("PRAGMA foreign_keys=ON")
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


def _receipt(db, kind, key):
    return db.execute("SELECT digest FROM catalog_receipts WHERE kind=? AND key=?", (kind, key)).fetchone()


class _GeneratedRegistration(NamedTuple):
    request: str
    sample_id: str | None
    payload: bytes | None
    recipe: bytes | None
    error: str | None

    def state(self):
        if self.sample_id is not None:
            return "succeeded", None
        if self.error is not None:
            return "failed", self.error
        return "pending", None


class _GeneratedAttempt(NamedTuple):
    number: int
    status: str
    reason: str | None
    payload_sha256: str | None


def _check_generated(db, row):
    """Validate one registration against its receipt in the caller's snapshot."""
    request, sample, payload, recipe, error = row
    receipt = _receipt(db, "generated", request)
    try:
        _check_request(request)
        if sample is None:
            if payload is not None or recipe is not None or receipt is not None:
                raise ValueError("Unsuccessful attempt has published content or a receipt")
            if error is not None and not isinstance(error, str):
                raise ValueError("Invalid failure reason")
            return None
        if not isinstance(sample, str) or not sample or error is not None:
            raise ValueError("Invalid successful registration row")
        if not isinstance(payload, bytes) or not isinstance(recipe, bytes):
            raise ValueError("Missing registration or recipe bytes")
        if receipt != (_registration_digest(sample, payload, recipe),):
            raise ValueError("Missing or changed registration receipt")
        original, saved = json.loads(payload), json.loads(recipe)
        if not isinstance(original, dict) or "content" not in original or "recipe" not in original:
            raise ValueError("Missing original payload fields")
        if original["recipe"] is not None and json_bytes(original["recipe"]) != json_bytes(saved):
            raise ValueError("Recipe disagrees with the original registration")
        return {"recipe": saved, "content": original["content"]}
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Inconsistent generated registration {request!r}: {exc}") from exc


def _generated_request(db, request):
    row = db.execute("SELECT request,id,registration,recipe,error FROM generated WHERE request=?",
                     (request,)).fetchone()
    if row is not None:
        registration = _GeneratedRegistration(*row)
        _check_generated(db, registration)
        return registration
    if _receipt(db, "generated", request) is not None:
        raise ValueError(f"Inconsistent generated registration {request!r}: Receipt has no request")
    return None


def _latest_attempt(db, request, registration):
    row = db.execute("SELECT number,status,reason,payload_sha256 FROM generated_attempts WHERE request=? "
                     "ORDER BY number DESC LIMIT 1", (request,)).fetchone()
    attempt = _GeneratedAttempt(*row) if row is not None else None
    if ((registration is None and attempt is not None)
            or (registration is not None
                and (attempt is None or (attempt.status, attempt.reason) != registration.state()))):
        raise ValueError(f"Inconsistent generated registration {request!r}: Current attempt disagrees")
    return attempt


def _has_attempts(db):
    version, = db.execute("PRAGMA user_version").fetchone()
    if version not in (0, 1):
        raise ValueError(f"Unsupported dataset catalog schema: {version}")
    present = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='generated_attempts'").fetchone()
    if bool(present) != (version == 1):
        raise ValueError(f"Dataset catalog schema {version} disagrees with the generated attempt ledger")
    return version == 1


def _verify_generated(db, *, attempts, verify_source=None):
    states = {}
    for row in db.execute("SELECT request,id,registration,recipe,error FROM generated"):
        registration = _GeneratedRegistration(*row)
        saved = _check_generated(db, registration)
        if saved is not None and verify_source is not None:
            try:
                for reference in component_references(saved["recipe"]):
                    verify_source(reference["source_id"])
            except (ValueError, OSError) as exc:
                raise ValueError(f"Generated registration {registration.request!r}: {exc}") from exc
        if attempts:
            digest = None if registration.payload is None else hashlib.sha256(registration.payload).hexdigest()
            states[registration.request] = (*registration.state(), digest)
    orphan = db.execute(
        "SELECT r.key FROM catalog_receipts r LEFT JOIN generated g ON g.request=r.key "
        "WHERE r.kind='generated' AND g.request IS NULL"
    ).fetchone()
    if orphan is not None:
        raise ValueError(f"Inconsistent generated registration {orphan[0]!r}: Receipt has no request")
    if not attempts:
        return

    last = {}
    for request, *row in db.execute(
            "SELECT request,number,status,reason,payload_sha256 FROM generated_attempts ORDER BY request,number"):
        attempt = _GeneratedAttempt(*row)
        number, status, reason, digest = attempt
        previous = last.get(request)
        if (number != (1 if previous is None else previous.number + 1)
                or (previous is not None and previous.status not in ("failed", "superseded"))):
            raise ValueError(f"Inconsistent generated registration {request!r}: Invalid attempt sequence")
        if status not in ("pending", "failed", "succeeded", "superseded") or (
                not isinstance(reason, str) if status == "failed" else reason is not None):
            raise ValueError(f"Inconsistent generated registration {request!r}: Invalid attempt status")
        if digest is not None:
            try:
                check_digest(digest)
            except ValueError as exc:
                raise ValueError(f"Inconsistent generated registration {request!r}: Invalid attempt payload") from exc
        last[request] = attempt
    for request in states.keys() | last.keys():
        attempt, expected = last.get(request), states.get(request)
        if attempt is None or expected is None or (attempt.status, attempt.reason) != expected[:2]:
            raise ValueError(f"Inconsistent generated registration {request!r}: Current attempt disagrees")
        if expected[2] is not None and attempt.payload_sha256 != expected[2]:
            raise ValueError(f"Inconsistent generated registration {request!r}: Attempt payload disagrees")


def _create_attempts(db):
    db.execute(
        "CREATE TABLE generated_attempts ("
        "request TEXT NOT NULL REFERENCES generated(request), number INTEGER NOT NULL CHECK(number>0), "
        "status TEXT NOT NULL CHECK(status IN ('pending','failed','succeeded','superseded')), reason TEXT, "
        "payload_sha256 TEXT, CHECK((status='failed') = (reason IS NOT NULL)), PRIMARY KEY(request,number))"
    )
    for row in db.execute("SELECT request,id,registration,recipe,error FROM generated"):
        registration = _GeneratedRegistration(*row)
        digest = None if registration.payload is None else hashlib.sha256(registration.payload).hexdigest()
        db.execute("INSERT INTO generated_attempts VALUES (?,1,?,?,?)",
                   (registration.request, *registration.state(), digest))
    db.execute("PRAGMA user_version=1")


def _reader_source(store, dataset_class):
    """Capture the import tree of the concrete Dataset, including project helpers."""
    from automl.experiment import replay

    module = sys.modules[dataset_class.__module__]
    origin = Path(module.__file__).resolve()
    project = origin.parent
    parts = module.__name__.split(".")
    if origin.name != "__init__.py":
        parts.pop()
    for part in reversed(parts):
        if project.name != part:
            raise ValueError(f"Cannot locate the project containing {module.__name__} at {origin}")
        project = project.parent
    if project.name == "src":
        project = project.parent
    # A worker was launched directly from the already-verified archive.
    return replay.source_id_for_tree(store, project) or replay.capture_source(store, project)


def _audit_catalog(store, receipt, db=None):
    """Load the bound reader in its saved project and audit this transaction's view."""
    from automl.experiment import replay

    source_id = receipt["source_id"]
    tree = replay.restore_source(store, source_id)
    script = Path(__file__).with_name("audit_reader.py").resolve()
    with TemporaryDirectory(dir=tree.parent, prefix="catalog-audit-") as directory:
        reply = Path(directory) / "versions.json"
        reader = receipt["reader"]
        command = [sys.executable, "-S", "-P", str(script), reader, str(store.resolve()), str(reply)]
        if db is not None:
            # A second connection to the catalog cannot see this writer's candidate.
            snapshot = Path(directory) / "catalog.sqlite3"
            snapshot.write_bytes(db.serialize())
            command.append(str(snapshot))
        result = subprocess.run(command, cwd=tree, env=replay.process_environment(tree, root=store),
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode or not reply.is_file():
            reason = (result.stderr.decode(errors="replace").strip()[-4096:]
                      or f"exited with status {result.returncode} without a result")
            raise ValueError(f"Catalog reader {reader} ({source_id}): {reason}")
        versions = set(json.loads(reply.read_bytes()))
    if db is not None:
        receipts = {key for (key,) in db.execute("SELECT key FROM catalog_receipts WHERE kind='version'")}
        if versions != receipts:
            raise ValueError(f"Catalog version receipts disagree with audited versions: {sorted(versions ^ receipts)}")
    return versions


def _check_format(db, receipt):
    binding = db.execute("SELECT key,digest FROM catalog_receipts WHERE kind='format'").fetchall()
    if binding != [(receipt["reader"], receipt["source_id"])]:
        raise ValueError("Missing or conflicting frozen catalog audit format")
    return _has_attempts(db)


def _catalog_paths(catalog):
    directory = next((p for p in catalog.parents if p.name == "datasets"), None)
    if directory is None:
        raise ValueError("Managed catalogs belong under store/datasets")
    store = directory.parent
    relative = catalog.relative_to(store).as_posix()
    receipt = store / "dataset_catalogs" / (hashlib.sha256(relative.encode()).hexdigest() + ".json")
    return store, relative, receipt


def _catalog_registration(catalog):
    _, relative, receipt = _catalog_paths(catalog)
    if not catalog.is_file():
        if receipt.exists():
            raise ValueError(f"Missing registered dataset catalog: {relative}")
        return None
    if not receipt.is_file():
        raise ValueError(f"Missing frozen catalog audit registration: {relative}")
    registration = json.loads(receipt.read_bytes())
    if registration["path"] != relative:
        raise ValueError(f"Conflicting catalog registration path: {relative}")
    check_digest(registration["source_id"])
    return registration


def _version_row(db, version_id, columns="id"):
    receipt = _receipt(db, "version", version_id)
    has_versions = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='versions'").fetchone()
    row = db.execute(f"SELECT {columns} FROM versions WHERE id=?", (version_id,)).fetchone() if has_versions else None
    if row is None and receipt is None:
        raise KeyError(f"Unregistered dataset version: {version_id}")
    if row is None or receipt != (None,):
        raise ValueError(f"Incomplete dataset version registration: {version_id}")
    request = db.execute(
        "SELECT 1 FROM requests q JOIN catalog_receipts r "
        "ON r.kind='request' AND r.key=q.id AND r.digest=q.version WHERE q.version=? LIMIT 1",
        (version_id,),
    ).fetchone()
    if request is None:
        raise ValueError(f"Dataset version has no confirmed creation request: {version_id}")
    return row


def registered_version(catalog: Path, version_id: str, columns: str = "id"):
    """Look up a published version without creating tables, files or requests."""
    registration = _catalog_registration(catalog)
    if registration is None:
        raise KeyError(f"Unregistered dataset version: {version_id}")
    with connect(catalog, read_only=True) as db:
        db.execute("BEGIN")
        _check_format(db, registration)
        return _version_row(db, version_id, columns)


def _read_generated(db, sample_id, *, attempts):
    row = db.execute("SELECT request,id,registration,recipe,error FROM generated WHERE id=?", (sample_id,)).fetchone()
    if row is None:
        raise KeyError(sample_id)
    registration = _GeneratedRegistration(*row)
    saved = _check_generated(db, registration)
    if attempts:
        _latest_attempt(db, registration.request, registration)
    return registration, saved


def registered_generated(catalog: Path, sample_id: str) -> dict:
    """Read a generated sample with its receipt from one catalog snapshot."""
    registration = _catalog_registration(catalog)
    if registration is None:
        raise KeyError(sample_id)
    with connect(catalog, read_only=True) as db:
        db.execute("BEGIN")
        attempts = _check_format(db, registration)
        _, saved = _read_generated(db, sample_id, attempts=attempts)
        return saved


class CatalogDataset(Dataset):
    """Fixed version requests and immutable registrations in store/datasets/.

    catalog_reader names a lightweight audit function taking (store, connection).
    It returns registered version IDs, optionally with their sample membership.
    """

    catalog_reader: str

    def __init__(self, catalog: Path, version: str | None = None) -> None:
        self.catalog = catalog
        self.version = version

    def _initialize_catalog(self):
        from automl.experiment.replay import source_publication

        # Only registration opens this path for writing. Publish the inventory
        # receipt after the format binding in the database is durable.
        store, relative, target = _catalog_paths(self.catalog)
        inventory = target.parent
        inventory.mkdir(parents=True, exist_ok=True)
        with source_publication(store), target.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                receipt = json.loads(target.read_bytes())
                if not self.catalog.is_file():
                    raise ValueError(f"Missing registered dataset catalog: {relative}")
                with connect(self.catalog, read_only=True) as db:
                    db.execute("BEGIN")
                    _check_format(db, receipt)
            else:
                pending = target.with_suffix(".pending")
                if pending.exists():
                    receipt = json.loads(pending.read_bytes())
                else:
                    if self.catalog.exists():
                        raise ValueError(f"Missing frozen catalog audit registration: {relative}")
                    cls = type(self)
                    receipt = {"path": relative, "reader": cls.catalog_reader,
                               "source_id": _reader_source(store, cls),
                               "implementation": cls.__module__ + "." + cls.__qualname__}
                    _audit_catalog(store, receipt)
                    with NamedTemporaryFile(dir=inventory, delete=False) as stream:
                        staging = Path(stream.name)
                        try:
                            stream.write(json_bytes(receipt))
                            stream.flush()
                            os.fsync(stream.fileno())
                            os.replace(staging, pending)
                        finally:
                            staging.unlink(missing_ok=True)
                    sync_path(inventory)
                self._create_bound_catalog(receipt)
                os.replace(pending, target)
                sync_path(inventory)
            if receipt["path"] != relative or receipt["reader"] != self.catalog_reader:
                raise ValueError(f"Conflicting catalog format for {relative}")
            check_digest(receipt["source_id"])

    def _create_bound_catalog(self, receipt):
        self.catalog.parent.mkdir(parents=True, exist_ok=True)
        with connect(self.catalog) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone():
                _check_format(db, receipt)
            else:
                db.execute("CREATE TABLE requests (id TEXT PRIMARY KEY, version TEXT NOT NULL)")
                db.execute("CREATE TABLE catalog_receipts (kind TEXT, key TEXT, digest TEXT, PRIMARY KEY(kind,key))")
                db.execute("CREATE TABLE generated (request TEXT PRIMARY KEY, id TEXT UNIQUE, "
                           "registration BLOB, recipe BLOB, error TEXT)")
                _create_attempts(db)
                db.execute("INSERT INTO catalog_receipts VALUES ('format',?,?)",
                           (receipt["reader"], receipt["source_id"]))
        sync_path(self.catalog.parent)

    def _register_fixed(self, db, request_id, version_id, schema="id TEXT PRIMARY KEY", *metadata):
        """Publish only versions understood by the immutable reader for this catalog format."""
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
            if db.execute("SELECT 1 FROM catalog_receipts WHERE kind='version'").fetchone():
                raise ValueError("Missing registered versions table")
            db.execute(f"CREATE TABLE versions ({schema})")
        row = db.execute("SELECT 1 FROM versions WHERE id=?", (version_id,)).fetchone()
        if row is not None:
            _version_row(db, version_id)
        else:
            values = (version_id, *metadata)
            db.execute(f"INSERT INTO versions VALUES ({','.join('?' for _ in values)})", values)
            db.execute("INSERT INTO catalog_receipts VALUES ('version',?,NULL)", (version_id,))
        db.execute("INSERT INTO requests VALUES (?, ?)", (request_id, version_id))
        db.execute("INSERT INTO catalog_receipts VALUES ('request',?,?)", (request_id, version_id))
        self._audit_changes(db)

    def _audit_changes(self, db):
        """Validate candidate rows in their transaction, under the published format."""
        store, relative, target = _catalog_paths(self.catalog)
        receipt = json.loads(target.read_bytes())
        if receipt["path"] != relative or receipt["reader"] != self.catalog_reader:
            raise ValueError(f"Conflicting catalog format for {relative}")
        _check_format(db, receipt)
        _audit_catalog(store, receipt, db)

    @staticmethod
    def _record_registration(db, request, sample, registration, recipe):
        db.execute("INSERT OR REPLACE INTO catalog_receipts VALUES ('generated',?,?)",
                   (request, _registration_digest(sample, registration, recipe)))

    def _prepare_version(self):
        """Validate and retain inputs, returning their logical ID and fixed metadata."""
        raise NotImplementedError(f"{type(self).__name__} does not implement version creation")

    def create_version(self, request_id: str) -> str:
        _check_request(request_id)
        self._initialize_catalog()
        with connect(self.catalog, create=False) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version FROM requests WHERE id=?", (request_id,)).fetchone()
            receipt = _receipt(db, "request", request_id)
            if row != receipt:
                raise ValueError(f"Inconsistent dataset creation receipt: {request_id}")
            if row is None:
                version, metadata = self._prepare_version()
                self._register_fixed(db, request_id, version, *metadata)
            else:
                version, = row
                try:
                    _version_row(db, version)
                except KeyError as exc:
                    raise ValueError(f"Missing dataset version {version} for request {request_id}") from exc
        self.version = version
        return version

    def _check_recipe(self, recipe, content):
        """Validate a recipe under the dataset's original comparison criteria."""
        raise ValueError(f"{type(self).__name__} has no generated recipe verification criteria")

    def register_generated(self, request_id: str, *, recipe: Any = None, content: Any = None) -> str:
        from automl.experiment.replay import source_publication

        _check_request(request_id)
        self._initialize_catalog()
        with source_publication(_catalog_paths(self.catalog)[0]):
            return self._register_generated(request_id, recipe, content)

    def _register_generated(self, request_id, recipe, content):
        payload = failure = None
        try:
            payload = json_bytes({"recipe": recipe, "content": content})
        except (TypeError, ValueError) as exc:
            failure = exc
        digest = None if payload is None else hashlib.sha256(payload).hexdigest()

        # Commit the attempt before validation so readers see the current status.
        with connect(self.catalog, create=False) as db:
            db.execute("BEGIN IMMEDIATE")
            registration = _generated_request(db, request_id)
            has_attempts = _has_attempts(db)
            if registration is not None and registration.sample_id is not None:
                if has_attempts:
                    _latest_attempt(db, request_id, registration)
                if failure is not None:
                    raise failure
                return self._replay_generated(registration, payload)
            if not has_attempts:
                _verify_generated(db, attempts=False)
                _create_attempts(db)
            number = self._admit_generated_attempt(db, request_id, registration, digest)

        if failure is None:
            try:
                if recipe is None and content is None:
                    raise ValueError("registration needs a recipe or content")
                if recipe is not None:
                    self._check_recipe(recipe, content)
            except Exception as exc:
                failure = exc

        with connect(self.catalog, create=False) as db:
            db.execute("BEGIN IMMEDIATE")
            registration = _generated_request(db, request_id)
            attempt = _latest_attempt(db, request_id, registration)
            if attempt is None or attempt.number < number:
                raise ValueError(f"Inconsistent generated registration {request_id!r}: Admitted attempt is missing")
            if registration.sample_id is not None:
                return self._replay_generated(registration, payload)
            if attempt.number != number:
                raise ValueError(f"Generated registration {request_id!r} attempt {number} was superseded")
            if attempt.status == "failed":
                raise ValueError(attempt.reason)
            if attempt.payload_sha256 != digest:
                raise ValueError(f"Inconsistent generated registration {request_id!r}: Attempt payload disagrees")
            if failure is None:
                db.execute("SAVEPOINT candidate")
                try:
                    sample = uuid4().hex
                    encoded_recipe = json_bytes(json.loads(payload)["recipe"])
                    db.execute("UPDATE generated SET id=?,registration=?,recipe=? WHERE request=?",
                               (sample, payload, encoded_recipe, request_id))
                    self._record_registration(db, request_id, sample, payload, encoded_recipe)
                    db.execute("UPDATE generated_attempts SET status='succeeded' WHERE request=? AND number=?",
                               (request_id, number))
                    self._audit_changes(db)
                except Exception as exc:
                    db.execute("ROLLBACK TO candidate")
                    failure = exc
                else:
                    return sample
            reason = str(failure) or type(failure).__name__
            db.execute("UPDATE generated SET error=? WHERE request=?", (reason, request_id))
            db.execute("UPDATE generated_attempts SET status='failed',reason=? WHERE request=? AND number=?",
                       (reason, request_id, number))
        raise failure

    @staticmethod
    def _admit_generated_attempt(db, request_id, registration, digest):
        previous = _latest_attempt(db, request_id, registration)
        if previous is None:
            db.execute("INSERT INTO generated (request) VALUES (?)", (request_id,))
            number = 1
        else:
            if previous.status == "pending":
                if digest is not None and previous.payload_sha256 == digest:
                    # An exact concurrent replay can complete this same attempt.
                    return previous.number
                db.execute("UPDATE generated_attempts SET status='superseded' WHERE request=? AND number=?",
                           (request_id, previous.number))
            db.execute("UPDATE generated SET error=NULL WHERE request=?", (request_id,))
            number = previous.number + 1
        db.execute("INSERT INTO generated_attempts VALUES (?,?,'pending',NULL,?)", (request_id, number, digest))
        return number

    @staticmethod
    def _replay_generated(registration, payload):
        if payload != registration.payload:
            raise ValueError(f"registration {registration.request} has different content")
        return registration.sample_id

    def registration_status(self, request_id: str) -> dict:
        registration = _catalog_registration(self.catalog)
        if registration is None:
            return {"status": "unknown"}
        with connect(self.catalog, read_only=True) as db:
            db.execute("BEGIN")
            attempts = _check_format(db, registration)
            current = _generated_request(db, request_id)
            if attempts:
                _latest_attempt(db, request_id, current)
            if current is None:
                return {"status": "unknown"}
            status, reason = current.state()
            if status == "succeeded":
                return {"status": status, "sample_id": current.sample_id}
            if status == "failed":
                return {"status": status, "reason": reason}
            return {"status": status}

    def get_generated(self, sample_id: str) -> dict:
        return registered_generated(self.catalog, sample_id)

    @contextmanager
    def _generated_update(self, sample_id):
        from automl.experiment.replay import source_publication

        registration = _catalog_registration(self.catalog)
        if registration is None:
            raise KeyError(sample_id)
        with source_publication(_catalog_paths(self.catalog)[0]), connect(self.catalog, create=False) as db:
            db.execute("BEGIN IMMEDIATE")
            attempts = _check_format(db, registration)
            original, saved = _read_generated(db, sample_id, attempts=attempts)
            yield db, original, saved


def check_json_reference(recipe, content):
    """Validate the original comparison reference for datasets using matches_json."""
    digest = recipe.get("expected_sha256") if isinstance(recipe, dict) else None
    if content is None and digest is None:
        raise ValueError("Generated sample has no comparison reference: expected_sha256 is required")
    if isinstance(recipe, dict) and "expected_sha256" in recipe:
        check_digest(digest)
        if content is not None and hashlib.sha256(json_bytes(content)).hexdigest() != digest:
            raise ValueError("generated content differs from recipe expected_sha256")


def check_json_registration(recipe, content):
    """Check both inputs when using JSON recipes with no local execution hook."""
    check_json_reference(recipe, content)
    if recipe is not None and content is not None and (
        not isinstance(recipe, dict) or "expected_sha256" not in recipe
    ):
        raise ValueError("Cannot cross-check generated content against recipe without expected_sha256")


def audit_json_references(db):
    for request, payload, recipe in db.execute(
        "SELECT request,registration,recipe FROM generated WHERE id IS NOT NULL"
    ):
        try:
            check_json_registration(json.loads(recipe), json.loads(payload)["content"])
        except ValueError as exc:
            raise ValueError(f"Generated registration {request}: {exc}") from exc


def matches_json(saved, regenerated):
    """Compare JSON content under the original serialization, or its recorded digest."""
    check_json_reference(saved["recipe"], saved["content"])
    actual = json_bytes(regenerated)
    if saved["content"] is not None:
        return actual == json_bytes(saved["content"])
    recipe = saved["recipe"]
    expected = recipe.get("expected_sha256") if isinstance(recipe, dict) else None
    return hashlib.sha256(actual).hexdigest() == expected


def _verify_fixed_requests(db):
    requests = dict(db.execute("SELECT id,version FROM requests"))
    receipts = dict(db.execute("SELECT key,digest FROM catalog_receipts WHERE kind='request'"))
    for request in requests.keys() | receipts.keys():
        _check_request(request)
        version = requests.get(request)
        if not isinstance(version, str) or not version or receipts.get(request) != version:
            raise ValueError(f"Inconsistent dataset creation receipt: {request}")

    has_versions = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='versions'").fetchone()
    versions = {version for (version,) in db.execute("SELECT id FROM versions")} if has_versions else set()
    if any(not isinstance(version, str) or not version for version in versions):
        raise ValueError("Invalid dataset version ID")
    registered = set()
    for key, digest in db.execute("SELECT key,digest FROM catalog_receipts WHERE kind='version'"):
        if not isinstance(key, str) or not key or digest is not None:
            raise ValueError(f"Invalid dataset version receipt: {key}")
        registered.add(key)
    if versions != registered:
        raise ValueError(f"Incomplete dataset version registration(s): {sorted(versions ^ registered)}")
    requested = set(requests.values())
    if missing := requested - versions:
        raise ValueError(f"Creation requests reference missing dataset version(s): {sorted(missing)}")
    if orphaned := versions - requested:
        raise ValueError(f"Dataset version(s) without matching creation requests: {sorted(orphaned)}")
    return versions


def verify_catalogs(store, runs):
    """Audit each catalog with the reader bound to its format at registration."""
    from automl.experiment import replay

    checked_sources = set()

    def verify_source(source_id):
        if source_id not in checked_sources:
            with replay._source_archive(store, source_id) as bundle:
                for _ in replay._archive_files(bundle):
                    pass
            checked_sources.add(source_id)

    readers = {}
    issues = []
    for entry in (store / "dataset_catalogs").glob("*.json"):
        try:
            receipt = json.loads(entry.read_bytes())
            path = receipt["path"]
            if not (store / path).resolve().is_relative_to(store / "datasets"):
                raise ValueError("Invalid managed catalog path")
            if hashlib.sha256(path.encode()).hexdigest() != entry.stem:
                raise ValueError("Catalog registration path mismatch")
            check_digest(receipt["source_id"])
            readers[path] = receipt
        except (ValueError, OSError, KeyError, TypeError) as exc:
            issues.append({"item": "dataset_catalog", "path": str(entry), "reason": str(exc)})
    # Other Datasets may keep their own metadata or inputs under datasets/.
    # Only SQLite databases that carry a managed catalog schema need a receipt.
    missing_receipts = set()
    for catalog in (store / "datasets").rglob("*"):
        if not catalog.is_file() or catalog.name.endswith(("-wal", "-shm", "-journal")):
            continue
        path = catalog.relative_to(store).as_posix()
        if path in readers:
            continue
        try:
            with catalog.open("rb") as stream:
                if stream.read(16) != b"SQLite format 3\0":
                    continue
            with connect(catalog, read_only=True) as db:
                tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "catalog_receipts" in tables or {"requests", "generated"} <= tables:
                missing_receipts.add(path)
        except (OSError, sqlite3.Error) as exc:
            issues.append({"item": "dataset_catalog", "path": path, "reason": str(exc)})

    expected = {}
    for run in runs:
        for component, version in run.get("dataset_versions", {}).items():
            bindings = run.get("dataset_catalogs", {})
            if component not in bindings:
                issues.append({"item": "dataset_catalog", "run_id": run["id"], "component": component,
                               "reason": "Missing recorded catalog binding for opened Dataset"})
                continue
            path = bindings[component]
            if path is not None:
                expected.setdefault(path, set()).add(version)
                if path not in readers:
                    missing_receipts.add(path)
    for path in sorted(missing_receipts):
        issues.append({"item": "dataset_catalog", "path": path, "reason": "Missing frozen catalog audit registration"})

    for path, receipt in readers.items():
        try:
            with connect(store / path, read_only=True) as db:
                db.execute("BEGIN")
                if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("Catalog failed SQLite integrity check")
                attempts = _check_format(db, receipt)
                versions = _verify_fixed_requests(db)
                _verify_generated(db, attempts=attempts, verify_source=verify_source)
                extra = db.execute("SELECT kind,key FROM catalog_receipts "
                                   "WHERE kind IS NULL OR kind NOT IN ('format','version','request','generated')"
                                   ).fetchone()
                if extra is not None:
                    raise ValueError(f"Unknown catalog receipt: {extra[0]}/{extra[1]}")
                required = expected.get(path, set())
                if missing := required - versions:
                    raise ValueError(f"Unknown dataset version(s): {sorted(missing)}")
                _audit_catalog(store, receipt, db)
        except Exception as exc:
            issues.append({"item": "dataset_catalog", "path": path, "reason": str(exc)})
    return len(readers), issues
