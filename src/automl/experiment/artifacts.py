"""Persistent, content-verified run artifacts and checkpoint leases."""

import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from errno import ENOTEMPTY
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from automl.dataset.usage import validate_commit
from automl.paths import sync_path

from .checkpoint_writes import staging_directory
from .errors import ExperimentError
from .replay import manifest_digest
from .state import decode_states


ARTIFACT_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    kind TEXT NOT NULL,
    details TEXT NOT NULL,
    files TEXT NOT NULL,
    training_order INTEGER,
    checkpoint_state TEXT,
    CHECK (
        (kind = 'checkpoint' AND training_order IS NOT NULL
           AND checkpoint_state IS NOT NULL
           AND checkpoint_state IN ('retained', 'deleting', 'deleted'))
        OR (kind != 'checkpoint' AND checkpoint_state IS NULL)
    )
);
CREATE INDEX IF NOT EXISTS artifact_run_order
    ON artifacts(run_id, kind, checkpoint_state, training_order);
CREATE TABLE IF NOT EXISTS checkpoint_numbers (
    run_id TEXT PRIMARY KEY REFERENCES runs(id),
    last_number INTEGER NOT NULL CHECK(last_number > 0)
);
CREATE TABLE IF NOT EXISTS checkpoint_labels (
    run_id TEXT NOT NULL REFERENCES runs(id),
    label TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL REFERENCES artifacts(id),
    PRIMARY KEY(run_id, label)
);
CREATE TABLE IF NOT EXISTS checkpoint_users (
    checkpoint_id TEXT NOT NULL REFERENCES artifacts(id),
    user TEXT NOT NULL,
    PRIMARY KEY (checkpoint_id, user)
);
"""


def _record(row):
    try:
        details = json.loads(row["details"])
        files = json.loads(row["files"])
    except (ValueError, TypeError) as exc:
        raise ExperimentError("invalid_request", "Unreadable artifact record", artifact_id=row["id"]) from exc
    if not isinstance(files, dict) or not files or not isinstance(details, dict):
        raise ExperimentError("invalid_request", "Missing artifact file index or details", artifact_id=row["id"])
    return {
        "id": row["id"], "run_id": row["run_id"], "kind": row["kind"],
        "details": details, "files": files,
        "order": row["training_order"], "checkpoint_state": row["checkpoint_state"],
    }


def _filename(name):
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ExperimentError("invalid_request", "Invalid artifact filename or identifier", name=name)
    return name


def _copy_content(content, destination):
    """Hash exactly the bytes copied, even if an external input changes later."""
    digest = hashlib.sha256()
    size = 0
    if isinstance(content, (bytes, bytearray, memoryview)):
        source = BytesIO(content)
    else:
        source = Path(content).open("rb")
    with source as inp, destination.open("xb") as out:
        while block := inp.read(1 << 20):
            out.write(block)
            digest.update(block)
            size += len(block)
        out.flush()
        os.fsync(out.fileno())
    return {"size": size, "sha256": digest.hexdigest()}


class Artifacts:
    def __init__(self, store):
        self.store = store
        self.root = Path(store.root).resolve()

    @staticmethod
    def allocate_checkpoint_id(db, run_id):
        """Allocate a stable per-run serial; a failed proposal may leave a gap."""
        number = db.execute(
            "INSERT INTO checkpoint_numbers VALUES(?,1) ON CONFLICT(run_id) DO UPDATE "
            "SET last_number=last_number+1 RETURNING last_number", (run_id,)
        ).fetchone()[0]
        return f"{run_id}-C{number:06d}"

    def save(self, db, run_id, kind, files, *, details=None, order=None, artifact_id=None):
        """Store files and publish them in the caller's transaction."""
        if kind == "checkpoint" and artifact_id is None:
            artifact_id = self.allocate_checkpoint_id(db, run_id)
        with self.stage(run_id, kind, files, details=details, order=order, artifact_id=artifact_id) as publish:
            return publish(db)

    @contextmanager
    def stage(self, run_id, kind, files, *, details=None, order=None, artifact_id=None, checkpoint_attempt=None):
        """Write privately and yield a function to publish in a short transaction.

        Abandoned attempts leave no visible artifact. A losing concurrent
        writer discards its private directory without touching the winner.
        """
        if not files:
            raise ExperimentError("invalid_request", "An artifact needs at least one file", kind=kind)
        if kind == "checkpoint" and (not isinstance(order, int) or isinstance(order, bool)):
            raise ExperimentError("invalid_request", "Checkpoint needs an integer training order", order=order)
        _filename(run_id)
        if kind == "checkpoint" and artifact_id is None:
            raise ValueError("A checkpoint proposal needs an allocated ID")
        artifact_id = _filename(artifact_id or f"A{uuid4().hex}")
        if details is not None and not isinstance(details, dict):
            raise ExperimentError("invalid_request", "Artifact details must be a dictionary", kind=kind)
        metadata = json.dumps(details or {}, ensure_ascii=False, allow_nan=False)
        base = self.root / "runs" / run_id / "artifacts"
        if base.resolve() != base:
            raise ExperimentError("invalid_request", "Artifact directory has moved", run_id=run_id)
        base.mkdir(parents=True, exist_ok=True)
        if checkpoint_attempt is None:
            directory = Path(mkdtemp(dir=base, prefix=f"{artifact_id}-"))
        else:
            if kind != "checkpoint":
                raise ValueError("A checkpoint attempt owns only checkpoint files")
            directory = staging_directory(self.root, run_id, artifact_id, checkpoint_attempt)
            directory.mkdir(mode=0o700)
        index = {}
        published = False

        def publish(db):
            nonlocal published
            if db.execute("SELECT 1 FROM artifacts WHERE id = ?", (artifact_id,)).fetchone():
                raise ExperimentError("invalid_request", "Artifact ID already exists", artifact_id=artifact_id)
            if db.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone() is None:
                raise ExperimentError("not_found", "Unknown artifact owner", run_id=run_id)
            db.execute(
                "INSERT INTO artifacts(id,run_id,kind,details,files,training_order,checkpoint_state)"
                " VALUES(?,?,?,?,?,?,?)",
                (artifact_id, run_id, kind, metadata, json.dumps(index), order,
                 "retained" if kind == "checkpoint" else None),
            )
            self.store.touch(db, run_id)
            self.store.on_rollback(db, lambda: shutil.rmtree(directory, ignore_errors=True))
            published = True
            return artifact_id

        try:
            for name, content in files.items():
                filename = _filename(name)
                if kind == "checkpoint":
                    filename = f"step_{order}_{filename}"
                path = directory / filename
                entry = _copy_content(content, path)
                entry["path"] = path.relative_to(self.root).as_posix()
                index[name] = entry
            sync_path(directory)
            sync_path(base)
            sync_path(base.parent)
            yield publish
        finally:
            if not published:
                shutil.rmtree(directory, ignore_errors=True)

    @staticmethod
    def get(db, artifact_id):
        row = db.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
        if row is None:
            raise ExperimentError("not_found", "Artifact not found", artifact_id=artifact_id)
        return _record(row)

    @staticmethod
    def _rows(db, run_id):
        if run_id is None:
            return db.execute("SELECT * FROM artifacts ORDER BY rowid")
        return db.execute("SELECT * FROM artifacts WHERE run_id = ? ORDER BY rowid", (run_id,))

    def list(self, db, run_id=None):
        return [_record(row) for row in self._rows(db, run_id)]

    @staticmethod
    def last_checkpoint(db, run_id):
        """The last published checkpoint, irrespective of its retention state."""
        row = db.execute("SELECT * FROM artifacts WHERE run_id=? AND kind='checkpoint' ORDER BY rowid DESC LIMIT 1",
                         (run_id,)).fetchone()
        return _record(row) if row else None

    @staticmethod
    def _retained(item):
        if item["kind"] != "checkpoint":
            raise ExperimentError("not_found", "Expected a checkpoint", checkpoint_id=item["id"])
        if item["checkpoint_state"] != "retained":
            raise ExperimentError("invalid_request", "Checkpoint is unavailable",
                                  checkpoint_id=item["id"], checkpoint_state=item["checkpoint_state"])

    def validate(self, db, item):
        self._retained(item)
        validate_commit(db, item["run_id"], item["id"], item["details"])
        if "states" not in item["files"]:
            raise ExperimentError("invalid_request", "Checkpoint has no state envelope", artifact_id=item["id"])
        states = self.check_envelope(item)
        for name in item["files"]:
            if name != "states":
                self._checked_file(item, name)
        return states

    def check_envelope(self, item):
        try:
            states = decode_states(self._checked_file(item, "states", load=True))
            details = item["details"]
            if states["progress"] != details.get("progress") or sorted(states["models"]) != details.get("model_names"):
                raise ValueError("Checkpoint envelope disagrees with recorded progress or model names")
        except ValueError as exc:
            raise ExperimentError("invalid_request", str(exc), artifact_id=item["id"]) from exc
        return states

    @staticmethod
    def _file_identity(item, name):
        entry = item["files"].get(name)
        if (not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
                or type(entry.get("size")) is not int or entry["size"] < 0):
            raise ExperimentError("invalid_request", "Missing file identity", artifact_id=item["id"], name=name)
        return entry["sha256"], entry["size"]

    def input_identity(self, item, reference, producer):
        """Bind the raw copy to the code, configuration and state of its concrete producer."""
        digest, size = self._file_identity(item, "states")
        if producer["id"] != item["run_id"] or any(
                not isinstance(producer.get(key), str) or not re.fullmatch("[0-9a-f]{64}", producer[key])
                for key in ("source_id", "manifest_sha256")):
            raise ExperimentError("invalid_request", "Checkpoint lacks its producer's replay identity",
                                  checkpoint_id=item["id"])
        return {"checkpoint_id": item["id"], "source_run": item["run_id"], "source_kind": item["kind"],
                "source_id": producer["source_id"], "source_manifest_sha256": producer["manifest_sha256"],
                "source_config_sha256": manifest_digest(producer["config"]),
                "model_names": item["details"]["model_names"],
                "reference": reference, "states_sha256": digest, "states_size": size}

    def checkpoint_input(self, db, run, *, verify_source_file=False):
        """Check the accepted raw copy against its own producer, independent of branch ancestry."""
        origin = self.get(db, run["initial_checkpoint"])
        copied = self.get(db, run["input_checkpoint_artifact"])
        identity = self.input_identity(origin, run["checkpoint_reference"], self.store.run(db, origin["run_id"]))
        digest, size = self._file_identity(copied, "states")
        if (origin["kind"] not in {"checkpoint", "start_state"}
                or origin["kind"] != run.get("initial_state_kind")
                or origin["run_id"] != run.get("initial_checkpoint_run")
                or copied["kind"] != "input_checkpoint" or copied["run_id"] != run["id"]
                or copied["details"] != identity or digest != identity["states_sha256"]
                or size != identity["states_size"]):
            raise ExperimentError("invalid_request", "Independent checkpoint input disagrees with its source",
                                  run_id=run["id"], checkpoint_id=origin["id"], artifact_id=copied["id"])
        if origin["kind"] == "checkpoint":
            validate_commit(db, origin["run_id"], origin["id"], origin["details"])
        if verify_source_file and origin["checkpoint_state"] not in {"deleting", "deleted"}:
            self._checked_file(origin, "states")
        return copied, origin

    def prediction_input(self, db, run, *, verify_source_file=False):
        copy = self.get(db, run["input_predictions_artifact"])
        original_id = run.get("prediction_artifact")
        details = copy["details"]
        digest, size = self._file_identity(copy, "predictions")
        if (copy["kind"] != "input_predictions" or copy["run_id"] != run["id"]
                or details.get("artifact_id") != original_id or details.get("run_id") != run.get("prediction_run")
                or details.get("external_path") != run.get("predictions")
                or bool(original_id) == bool(run.get("predictions"))
                or details["predictions_sha256"] != digest or details["predictions_size"] != size):
            raise ValueError("Prediction input copy disagrees with the accepted input")
        if original_id:
            original = self.get(db, original_id)
            if (original["run_id"] != run.get("prediction_run") or len(original["files"]) != 1
                    or original["kind"] not in {"predictions", "prediction", "input_predictions", "artifact", "output"}):
                raise ValueError("Prediction input has an inconsistent producer or kind")
            name = next(iter(original["files"]))
            if (details["source_kind"] != original["kind"] or details["source_name"] != name
                    or self._file_identity(original, name) != (digest, size)):
                raise ValueError("Prediction input copy differs from the published source file")
            if verify_source_file:
                self._checked_file(original, name)
        elif details["source_kind"] is not None or details["source_name"] is not None:
            raise ValueError("External prediction input unexpectedly declares a source artifact")

    def check_start(self, db, run, event):
        """Compare a stage's actual input with its own publication and its accepted origin."""
        item = self.get(db, event["artifact_id"])
        stage = event["stage"]
        if item["run_id"] != run["id"]:
            raise ValueError("Start-state artifact belongs to a different run")
        if stage == "train":
            source = run.get("input_checkpoint_artifact")
            if run.get("mode") == "resume":
                origin = self.get(db, run["initial_checkpoint"])
                if any(event[key] != origin["details"][key] for key in ("progress", "model_names")):
                    raise ValueError("Restored start state has different progress or model names")
        elif stage == "evaluate":
            from .evaluations import evaluation_target

            target = evaluation_target(db, run["id"], event["evaluation_id"])
            if not isinstance(target, dict):
                raise ValueError("Evaluation has no structured start-state target")
            checkpoint = target.get("checkpoint_id")
            if checkpoint != event.get("checkpoint_id"):
                raise ValueError("Evaluation start state references a different checkpoint")
            if checkpoint:
                origin = self.get(db, checkpoint)
                if origin["kind"] != "checkpoint" or target.get("source_run") != origin["run_id"]:
                    raise ValueError("Evaluation start state has an inconsistent checkpoint producer")
            if item["kind"] == "input_predictions":
                if target.get("input_predictions_artifact"):
                    if item["id"] != target["input_predictions_artifact"]:
                        raise ValueError("Evaluation used a different prediction copy")
                elif (not target.get("predictions_sha256")
                      or item["files"]["predictions"]["sha256"] != target["predictions_sha256"]
                      or item["details"].get("prediction_origin") != target.get("prediction_origin")):
                    raise ValueError("Evaluation prediction input differs from its reserved target")
                return
            source = target.get("input_checkpoint_artifact") or checkpoint
            if source != checkpoint and (source != run.get("input_checkpoint_artifact")
                                         or checkpoint != run.get("initial_checkpoint")):
                raise ValueError("Evaluation used a different checkpoint copy")
        else:
            raise ValueError("Unknown start-state stage")
        if item["kind"] != "start_state" or item["details"] != {k: v for k, v in event.items() if k != "artifact_id"}:
            raise ValueError("Start-state record disagrees with its publication")
        if stage == "train":
            self.dataset_bindings(item, run, event)
        file = item["files"]["states"]
        if (event["source_artifact"] != source or event["states_sha256"] != file["sha256"]
                or event["states_size"] != file["size"]):
            raise ValueError("Start-state source or serialized state differs from publication")

    @staticmethod
    def dataset_bindings(point, owner, publication):
        """Match a training boundary to the version bindings confirmed at publication."""
        versions = point["details"].get("dataset_versions")
        recorded = {**owner.get("versions", {}), **owner.get("dataset_versions", {})}
        if (point["run_id"] != owner["id"] or not isinstance(versions, dict)
                or publication.get("dataset_versions") != versions
                or any(not isinstance(v, str) or not v or recorded.get(k) != v for k, v in versions.items())):
            raise ExperimentError("invalid_request", "Missing or inconsistent dataset bindings at recovery point",
                                  checkpoint_id=point["id"])
        return versions

    def set_label(self, db, run, label, checkpoint_id):
        """Assign a run-local name to a specific retained checkpoint."""
        if not isinstance(label, str) or not label or ":" in label:
            raise ExperimentError("invalid_request", "Expected a nonempty checkpoint label without a colon")
        item = self.get(db, checkpoint_id)
        if item["run_id"] != run:
            raise ExperimentError("invalid_request", "Checkpoint label and checkpoint have different owners")
        self.validate(db, item)
        db.execute("INSERT INTO checkpoint_labels VALUES(?,?,?) ON CONFLICT(run_id,label) "
                   "DO UPDATE SET checkpoint_id=excluded.checkpoint_id", (run, label, checkpoint_id))
        self.store.event(db, run, "checkpoint_labeled", {"label": label, "checkpoint_id": checkpoint_id})
        return checkpoint_id

    def resolve(self, db, ref, *, excluded=None):
        """Resolve a concrete ID, an explicitly assigned RUN:label, or a training-order run selection."""
        if not isinstance(ref, str) or not ref:
            raise ExperimentError("invalid_request", "Expected a checkpoint reference", ref=ref)
        row = db.execute("SELECT * FROM artifacts WHERE id = ?", (ref,)).fetchone()
        if row is not None:
            item = _record(row)
            self.validate(db, item)
            return item
        if ":" in ref:
            run, label = ref.split(":", 1)
            row = db.execute("SELECT checkpoint_id FROM checkpoint_labels WHERE run_id=? AND label=?",
                             (run, label)).fetchone()
            if row is None:
                raise ExperimentError("not_found", "Checkpoint label not found", ref=ref)
            item = self.get(db, row["checkpoint_id"])
            if item["run_id"] != run:
                raise ExperimentError("invalid_request", "Checkpoint label has an inconsistent owner", ref=ref)
            self.validate(db, item)
            return item
        run = ref
        if db.execute("SELECT 1 FROM runs WHERE id = ?", (run,)).fetchone() is None:
            raise ExperimentError("not_found", "Checkpoint reference not found", ref=ref)
        candidates = db.execute(
            "SELECT * FROM artifacts WHERE run_id = ? AND kind = 'checkpoint'"
            " ORDER BY training_order DESC, rowid DESC", (run,),
        )
        issues = [] if excluded is None else excluded
        skipped = {entry["checkpoint_id"] for entry in issues}
        for row in candidates:
            if row["id"] in skipped:
                continue
            try:
                item = _record(row)
                self.validate(db, item)
            except (ExperimentError, ValueError, TypeError) as exc:
                issues.append({"checkpoint_id": row["id"], "reason": str(exc)})
            else:
                return item
        raise ExperimentError("invalid_request", "No usable checkpoint remains", run_id=run, issues=issues)

    def acquire(self, db, checkpoint_id, user):
        """Pin a retained checkpoint within the transaction accepting its use."""
        item = db.execute("SELECT id,kind,checkpoint_state FROM artifacts WHERE id=?", (checkpoint_id,)).fetchone()
        if item is None:
            raise ExperimentError("not_found", "Artifact not found", artifact_id=checkpoint_id)
        self._retained(item)
        db.execute("INSERT OR IGNORE INTO checkpoint_users(checkpoint_id,user) VALUES (?,?)",
                   (checkpoint_id, user))

    @staticmethod
    def release(db, user, checkpoint_id=None):
        if checkpoint_id is None:
            db.execute("DELETE FROM checkpoint_users WHERE user = ?", (user,))
        else:
            db.execute("DELETE FROM checkpoint_users WHERE user = ? AND checkpoint_id = ?",
                       (user, checkpoint_id))

    @staticmethod
    def release_run(db, run_id):
        """Release start-state and per-evaluation leases after confirmed process exit."""
        db.execute("DELETE FROM checkpoint_users WHERE user = ? OR instr(user, ?) = 1",
                   (run_id, run_id + ":"))

    def _location(self, item, name):
        if name not in item["files"]:
            raise ExperimentError("not_found", "File not found in artifact", artifact_id=item["id"], name=name)
        entry = item["files"][name]
        if (not isinstance(entry, dict) or not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("sha256"), str) or not isinstance(entry.get("size"), int)):
            raise ExperimentError("invalid_request", "Incomplete artifact file entry", artifact_id=item["id"],
                                  name=name)
        relative = Path(entry["path"])
        base = self.root / "runs" / _filename(item["run_id"]) / "artifacts"
        path = self.root / relative
        if (relative.is_absolute() or "\x00" in str(relative) or ".." in relative.parts or path.parent.parent != base
                or not path.parent.name.startswith(item["id"] + "-") or path.resolve() != path):
            raise ExperimentError("invalid_request", "Invalid stored artifact path", artifact_id=item["id"],
                                  path=str(relative))
        return path

    def _checked_file(self, item, name, *, load=False):
        if item["kind"] == "checkpoint":
            self._retained(item)
        path = self._location(item, name)
        entry = item["files"][name]
        try:
            with path.open("rb") as file:
                if load:
                    data = file.read()
                    digest = hashlib.sha256(data).hexdigest()
                else:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                size = os.fstat(file.fileno()).st_size
        except OSError as exc:
            raise ExperimentError("invalid_request", f"Cannot read artifact file: {exc}",
                                  artifact_id=item["id"], path=entry["path"]) from exc
        if digest != entry["sha256"]:
            raise ExperimentError("invalid_request", "Artifact SHA-256 mismatch", artifact_id=item["id"],
                                  path=entry["path"], expected=entry["sha256"], actual=digest)
        if size != entry["size"]:
            raise ExperimentError("invalid_request", "Artifact file size mismatch", artifact_id=item["id"],
                                  path=entry["path"])
        return data if load else path

    def path(self, db, artifact_id, name):
        return self._checked_file(self.get(db, artifact_id), name)

    def read(self, db, artifact_id, name):
        return self._checked_file(self.get(db, artifact_id), name, load=True)

    def delete(self, checkpoint_id):
        # Commit the intent before the first unlink. Concurrent users and crash
        # recovery both see the same state even if only half the files are gone.
        with self.store.transaction(write=True) as db:
            item = self.get(db, checkpoint_id)
            if item["kind"] != "checkpoint":
                raise ExperimentError("not_found", "Expected a checkpoint", checkpoint_id=checkpoint_id)
            if item["checkpoint_state"] == "deleted":
                return {"checkpoint_id": checkpoint_id, "result": "deleted"}
            if item["checkpoint_state"] == "retained":
                from .admission import prepare_owner

                users = db.execute("SELECT user FROM checkpoint_users WHERE checkpoint_id=?",
                                   (checkpoint_id,)).fetchall()
                uncertain = []
                for (user,) in users:
                    if user.startswith("prepare:"):
                        state = prepare_owner(self.store, user)
                        if state == "finished":
                            self.release(db, user, checkpoint_id)
                        elif state == "unknown":
                            uncertain.append({"user": user, "reason": "Preparation owner could not be confirmed"})
                if db.execute("SELECT 1 FROM checkpoint_users WHERE checkpoint_id=? LIMIT 1",
                              (checkpoint_id,)).fetchone():
                    result = {"checkpoint_id": checkpoint_id, "result": "in_use"}
                    if uncertain:
                        result["diagnostics"] = uncertain
                    return result
                db.execute("UPDATE artifacts SET checkpoint_state = 'deleting' WHERE id = ?", (checkpoint_id,))
                self.store.touch(db, item["run_id"])
        try:
            directories = set()
            for name in item["files"]:
                path = self._location(item, name)
                directories.add(path.parent)
                path.unlink(missing_ok=True)
            for directory in directories:
                try:
                    directory.rmdir()
                except FileNotFoundError:
                    pass  # Another caller may have finished this deletion.
                except OSError as exc:
                    if exc.errno != ENOTEMPTY:
                        raise
        except OSError as exc:
            raise ExperimentError("invalid_request", f"Checkpoint deletion incomplete: {exc}",
                                  checkpoint_id=checkpoint_id, checkpoint_state="deleting") from exc
        with self.store.transaction(write=True) as db:
            updated = db.execute("UPDATE artifacts SET checkpoint_state = 'deleted'"
                                 " WHERE id = ? AND checkpoint_state = 'deleting'", (checkpoint_id,))
            if updated.rowcount:
                self.store.touch(db, item["run_id"])
        return {"checkpoint_id": checkpoint_id, "result": "deleted"}

    def verify(self, db, run_id=None):
        report = {"checked": 0, "issues": [], "pending_deletions": []}
        for row in self._rows(db, run_id):
            if row["checkpoint_state"] == "deleting":
                report["pending_deletions"].append(row["id"])
            try:
                item = _record(row)
            except ExperimentError as exc:
                report["issues"].append({"run_id": row["run_id"], "artifact_id": row["id"],
                                         "reason": str(exc)})
                continue
            if item["checkpoint_state"] == "deleting":
                continue
            if item["kind"] == "checkpoint" and "states" not in item["files"]:
                report["issues"].append({"run_id": item["run_id"], "artifact_id": item["id"],
                                         "reason": "Checkpoint has no state envelope"})
            for name in item["files"]:
                report["checked"] += 1
                try:
                    if item["checkpoint_state"] == "deleted":
                        path = self._location(item, name)
                        if path.exists():
                            raise ValueError("Deleted checkpoint file still exists")
                    elif name == "states" and item["kind"] == "checkpoint":
                        self.check_envelope(item)
                    else:
                        self._checked_file(item, name)
                except (ExperimentError, OSError, ValueError, KeyError) as exc:
                    report["issues"].append({"run_id": item["run_id"], "artifact_id": item["id"],
                                             "name": name, "reason": str(exc)})
        return report
