"""Collect unreferenced frozen sources as an explicit store maintenance operation."""

import fcntl
import hashlib
import json
import sqlite3
import zipfile
from collections import defaultdict
from pathlib import Path

from automl.dataset.catalog import _audit_catalog, _check_format, connect, verify_catalogs
from automl.paths import sync_path
from automl.transform import component_references, validate_stages

from . import replay
from .errors import ExperimentError


_UNREADABLE = (ExperimentError, KeyError, TypeError, ValueError, OSError, sqlite3.Error, zipfile.BadZipFile)


def _object(payload):
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _scan_stages(stages, refer, owner):
    validate_stages(stages)
    for stage in stages:
        if component := stage["component"]:
            refer(component["source_id"], owner)


def _history_sources(db, root, refer, issues):
    records = []
    for run, payload in db.execute("SELECT id, record FROM runs"):
        owner = {"run_id": run}
        try:
            record = _object(payload)
            if record["id"] != run:
                raise ValueError("Run ID differs from its index")
            manifest, _ = replay.accepted_replay(root, record)
            refer(manifest["source_id"], owner)
            records.append(record)
        except _UNREADABLE as exc:
            issues.append({**owner, "reason": f"Uncertain run source: {exc}"})

    for ident, run, payload in db.execute("SELECT id,run_id,details FROM artifacts WHERE kind='input_checkpoint'"):
        owner = {"run_id": run, "artifact_id": ident}
        try:
            refer(_object(payload)["source_id"], owner)
        except _UNREADABLE as exc:
            issues.append({**owner, "reason": f"Uncertain checkpoint producer source: {exc}"})

    events = db.execute(
        "SELECT id, run_id, kind, payload FROM events WHERE kind IN ('evaluation_started', "
        "'evaluation_input_prepared','evaluation_conditions','evaluation_result')",
    )
    for event, run, kind, payload in events:
        owner = {"run_id": run, "event_id": event}
        try:
            data = _object(payload)
            if kind == "evaluation_result":
                _scan_stages(data.get("transform_stages", ()), refer, owner)
            elif kind == "evaluation_conditions":
                for field in ("previous_source", "source"):
                    if data.get(field) is not None:
                        refer(data[field], owner)
            else:
                target, conditions = data.get("target"), data.get("conditions")
                for item, field in ((target, "model_source_id"), (conditions, "source_id")):
                    if isinstance(item, dict) and item.get(field) is not None:
                        refer(item[field], owner)
        except _UNREADABLE as exc:
            issues.append({**owner, "reason": f"Uncertain evaluation source: {exc}"})

    for run, usage, payload in db.execute("SELECT run_id,usage_id,details FROM dataset_usage"):
        owner = {"run_id": run, "usage_id": usage}
        try:
            _scan_stages(_object(payload).get("transform_stages", ()), refer, owner)
        except _UNREADABLE as exc:
            issues.append({**owner, "reason": f"Uncertain usage source: {exc}"})
    return records


def _catalog_sources(root, records, refer, issues):
    inventory = root / "dataset_catalogs"
    published = set()
    pending = set()
    for entry in sorted([*inventory.glob("*.json"), *inventory.glob("*.pending")]):
        owner = {"catalog_receipt": entry.name}
        try:
            receipt = _object(entry.read_bytes())
            path = receipt["path"]
            relative = Path(path)
            catalog = root / relative
            if (relative.as_posix() != path or relative.is_absolute() or ".." in relative.parts
                    or len(relative.parts) < 2 or relative.parts[0] != "datasets"
                    or not catalog.resolve().is_relative_to(root / "datasets")
                    or hashlib.sha256(path.encode()).hexdigest() != entry.stem
                    or not all(isinstance(receipt.get(key), str) and receipt[key]
                               for key in ("reader", "implementation"))
                    or path in published or path in pending):
                raise ValueError("Invalid or conflicting catalog registration path")
            refer(receipt["source_id"], owner)
            unfinished = entry.suffix == ".pending"
            if unfinished:
                _audit_catalog(root, receipt)
            if not unfinished or catalog.exists():
                with connect(catalog, read_only=True) as db:
                    db.execute("BEGIN")
                    has_schema = db.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone()
                    if has_schema or not unfinished:
                        _check_format(db, receipt)
                        if db.execute("SELECT 1 FROM generated WHERE id IS NULL AND error IS NULL").fetchone():
                            raise ValueError("Pending generated recipe may still reference an unpublished source")
                        for request, recipe in db.execute("SELECT request,recipe FROM generated WHERE recipe IS NOT NULL"):
                            for reference in component_references(json.loads(recipe)):
                                refer(reference["source_id"], {**owner, "request_id": request})
            (pending if unfinished else published).add(path)
        except _UNREADABLE as exc:
            issues.append({**owner, "reason": f"Uncertain Dataset source: {exc}"})
    _, found = verify_catalogs(root, records)
    bound = {path for record in records for path in record.get("dataset_catalogs", {}).values()}
    issues.extend(issue for issue in found
                  if not (issue.get("path") in pending - bound
                          and issue["reason"] == "Missing frozen catalog audit registration"))


def _scan_files(root, references, issues):
    directory = root / "sources"
    known = {}
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        issues.append({"reason": "Source archive directory is invalid"})
        return known
    for path in sorted(directory.glob("*.zip")):
        identity = path.stem
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Source archive is not a regular file")
            with replay._source_archive(root, identity) as bundle:
                list(replay._archive_files(bundle))
            known[identity] = path
        except _UNREADABLE as exc:
            issues.append({"source_id": identity, "reason": str(exc)})
    for missing in sorted(references.keys() - known.keys()):
        issues.append({"source_id": missing, "references": references[missing],
                       "reason": "Referenced source archive is missing or invalid"})
    return known


def collect(store, *, quiescent=False, apply=False):
    if quiescent is not True or type(apply) is not bool:
        raise ExperimentError("invalid_request", "Source collection requires a quiescent store")
    if store.read_only:
        raise ExperimentError("invalid_request", "Source collection requires a writable maintenance session")

    root = store.root
    registry = root / ".preparing"
    registry.mkdir(exist_ok=True)
    with (registry / "lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ExperimentError("invalid_request", "Run admission is active") from exc
        with replay.source_publication(root, exclusive=True), store.transaction(write=True) as db:
            active = [row[0] for row in db.execute("SELECT id FROM runs WHERE status IN ('accepted','running')")]
            if active:
                raise ExperimentError("invalid_request", "Runs still occupy the store", runs=active)
            references = defaultdict(list)
            issues = []

            def refer(source_id, owner):
                references[replay._check_digest(source_id)].append(owner)

            if (db.execute("PRAGMA quick_check").fetchall()[0][0] != "ok"
                    or db.execute("PRAGMA foreign_key_check").fetchone()):
                issues.append({"reason": "History database consistency check failed"})
            records = _history_sources(db, root, refer, issues)
            _catalog_sources(root, records, refer, issues)
            known = _scan_files(root, references, issues)
            uncertain = bool(issues)
            sources = []
            for identity, path in known.items():
                if identity in references:
                    status = "referenced"
                elif uncertain:
                    status = "preserved_uncertain"
                elif not apply:
                    status = "unreferenced"
                else:
                    try:
                        path.unlink()
                    except OSError as exc:
                        status = "delete_failed"
                        issues.append({"source_id": identity, "reason": str(exc)})
                    else:
                        status = "deleted"
                sources.append({"source_id": identity, "status": status, "references": references.get(identity, [])})
            if any(item["status"] == "deleted" for item in sources):
                sync_path(root / "sources")
            return {"sources": sources, "issues": issues}
