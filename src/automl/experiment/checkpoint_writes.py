"""Own private checkpoint writes until publication or confirmed abandonment."""

import fcntl
import json
import logging
import os
import shutil
import socket
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from automl.paths import sync_path

from .errors import ExperimentError


def _marker(root, run_id, attempt):
    # Only use the private filenames generated at admission, also on a restore.
    if not isinstance(attempt, str) or len(attempt) != 32 or any(c not in "0123456789abcdef" for c in attempt):
        raise ValueError("Invalid checkpoint writer identity")
    directory = Path(root) / "runs" / run_id
    if Path(run_id).name != run_id or directory.resolve() != directory:
        raise ValueError("Invalid checkpoint writer directory")
    return directory / (".checkpoint-writer-" + attempt)


def staging_directory(root, run_id, candidate, attempt):
    prefix = run_id + "-C"
    if not isinstance(candidate, str) or not candidate.startswith(prefix):
        raise ValueError("Invalid checkpoint proposal identity")
    number = candidate.removeprefix(prefix)
    if not number.isascii() or not number.isdecimal():
        raise ValueError("Invalid checkpoint proposal identity")
    directory = _marker(root, run_id, attempt).parent / "artifacts" / f"{candidate}-{attempt}"
    if directory.resolve() != directory:
        raise ValueError("Checkpoint staging directory has moved")
    return directory


@dataclass
class _Writer:
    id: str
    owner: dict
    resolved: bool = False

    def finish(self):
        self.resolved = True


@contextmanager
def writer(root, run_id):
    from .engine import launch_owner

    identity = launch_owner()
    attempt = _Writer(uuid4().hex, {"host": identity["execution_host"], "process": identity["launcher_process"]})
    marker = _marker(root, run_id, attempt.id)
    with marker.open("xb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(attempt.id.encode("ascii"))
            stream.flush()
            os.fsync(stream.fileno())
            sync_path(marker.parent)
            yield attempt
        finally:
            if attempt.resolved:
                try:
                    marker.unlink(missing_ok=True)
                except OSError as exc:
                    logging.getLogger(__name__).warning("Deferred checkpoint writer cleanup %s: %s", attempt.id, exc)


def in_progress(root, run, *, wait=False):
    """The writer holds its lock from before acceptance through publication or failure."""
    from .engine import _alive

    pending = run.get("pending_checkpoints", {})
    if not isinstance(pending, dict):
        raise OSError("Checkpoint writer record is invalid")
    for attempt, details in pending.items():
        if not isinstance(details, dict) or details.get("attempt_id", attempt) != attempt:
            raise OSError(f"Checkpoint writer record disagrees with the attempt: {attempt}")
        marker = _marker(root, run["id"], attempt)
        if marker.is_symlink():
            raise OSError(f"Checkpoint writer lock has moved: {attempt}")
        try:
            stream = marker.open("rb")
        except FileNotFoundError:
            owner = details.get("writer")
            if (isinstance(owner, dict) and owner.get("host") == socket.gethostname()
                    and _alive(owner.get("process")) is False):
                continue
            raise OSError(f"Checkpoint writer termination is unconfirmed: {attempt}") from None
        with stream:
            if details.get("attempt_id") is not None and stream.read(len(attempt) + 1) != attempt.encode("ascii"):
                raise OSError(f"Checkpoint writer lock identity disagrees with the accepted attempt: {attempt}")
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                return True
    return False


def _publication(db, run, checkpoint):
    return db.execute(
        "SELECT payload FROM events WHERE run_id=? AND kind='checkpoint' AND json_valid(payload) "
        "AND json_extract(payload,'$.checkpoint_id')=?", (run, checkpoint),
    ).fetchall()


def verify_publication(store, db, point, event):
    attempt = event.get("attempt_id")
    if attempt is None:
        return
    run, checkpoint = point["run_id"], point["id"]
    rows = db.execute("SELECT payload FROM events WHERE run_id=? AND kind='checkpoint_save_accepted' "
                      "AND json_valid(payload) AND json_extract(payload,'$.attempt_id')=?", (run, attempt)).fetchall()
    accepted = json.loads(rows[0][0]) if len(rows) == 1 else {}
    if accepted.get("checkpoint_id") != checkpoint or accepted.get("progress") != point["details"].get("progress"):
        raise ValueError("Checkpoint publication has no matching accepted save attempt")
    directory = staging_directory(store.root, run, checkpoint, attempt).relative_to(store.root)
    if any(Path(entry["path"]).parent != directory for entry in point["files"].values()):
        raise ValueError("Checkpoint publication does not match its staging directory")


def _directory_reference(db, path):
    for artifact, manifest in db.execute("SELECT id,files FROM artifacts"):
        files = json.loads(manifest)
        if not isinstance(files, dict) or not files:
            raise ValueError(f"Uncertain file reference for artifact {artifact}")
        for entry in files.values():
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"]:
                raise ValueError(f"Uncertain file reference for artifact {artifact}")
            reference = Path(entry["path"])
            if reference.is_absolute() or ".." in reference.parts or "\x00" in str(reference):
                raise ValueError(f"Uncertain file reference for artifact {artifact}")
            if reference.is_relative_to(path):
                return artifact
    return None


def _cleanup_attempt(store, db, run, details):
    attempt, checkpoint = details["attempt_id"], details["checkpoint_id"]
    directory = staging_directory(store.root, run, checkpoint, attempt)
    marker = _marker(store.root, run, attempt)
    if marker.is_symlink():
        raise ValueError("Checkpoint writer lock has moved")
    # A recorded failure is also proof that the publish path closed. The
    # normal writer unlinks its marker only after recording that outcome.
    if marker.exists() and in_progress(store.root, {"id": run, "pending_checkpoints": {attempt: details}}):
        raise ValueError("Checkpoint attempt still owns its writer lock")

    reference = _directory_reference(db, directory.relative_to(store.root))
    publication = _publication(db, run, checkpoint)
    artifact = db.execute("SELECT run_id,kind,files FROM artifacts WHERE id=?", (checkpoint,)).fetchone()
    result = db.execute("SELECT result FROM requests WHERE scope=? AND request_id=?",
                        ("checkpoint-result:" + run, details.get("request_id"))).fetchone()
    if reference:
        raise ValueError(f"Checkpoint staging directory is referenced by {reference}")
    if artifact or publication or (result and json.loads(result["result"]) == checkpoint):
        if artifact is None or (artifact["run_id"], artifact["kind"]) != (run, "checkpoint") or len(publication) != 1:
            raise ValueError("Checkpoint publication is inconsistent")
        winner = json.loads(publication[0]["payload"]).get("attempt_id")
        if not winner or winner == attempt:
            raise ValueError("Staging directory belongs to a published or unconfirmed attempt")
        winner_path = staging_directory(store.root, run, checkpoint, winner).relative_to(store.root)
        if any(Path(entry["path"]).parent != winner_path for entry in json.loads(artifact["files"]).values()):
            raise ValueError("Checkpoint publication does not match its winning attempt")

    try:
        directory.lstat()
    except FileNotFoundError:
        removed = False
    else:
        shutil.rmtree(directory)
        sync_path(directory.parent)
        removed = True
    marker.unlink(missing_ok=True)
    return removed


def cleanup(store, db, record):
    """Collect private files of recorded failures without inferring publication state."""
    run = record["id"]
    report = {"run_id": run, "cleaned_attempts": [], "issues": []}
    accepted = {}
    failed = {}
    rows = db.execute("SELECT id,kind,payload FROM events WHERE run_id=? AND "
                      "kind IN ('checkpoint_save_accepted','checkpoint_failed') ORDER BY id", (run,))
    for row in rows:
        try:
            data = json.loads(row["payload"])
            if not isinstance(data, dict):
                raise ValueError("Invalid checkpoint attempt event")
            attempt = data.get("attempt_id")
            if attempt is None:
                continue  # Older save events have no recoverable staging directory.
            events = accepted if row["kind"] == "checkpoint_save_accepted" else failed
            events.setdefault(attempt, []).append((row["id"], data))
        except (TypeError, ValueError) as exc:
            report["issues"].append({"event_id": row["id"], "reason": str(exc)})
    for attempt, failures in failed.items():
        event, data = failures[0]
        try:
            admissions = accepted.get(attempt, ())
            if len(admissions) != 1 or len(failures) != 1:
                raise ValueError("Checkpoint failure does not identify a unique accepted attempt")
            admission, details = admissions[0]
            if (admission >= event or any(data.get(key) != value for key, value in details.items())
                    or attempt in record.get("pending_checkpoints", {})):
                raise ValueError("Checkpoint failure does not identify a settled accepted attempt")
            directory = staging_directory(store.root, run, details["checkpoint_id"], attempt)
            marker = _marker(store.root, run, attempt)
            if not any(path.exists() or path.is_symlink() for path in (directory, marker)):
                continue
            if _cleanup_attempt(store, db, run, details):
                report["cleaned_attempts"].append(attempt)
        except (AttributeError, OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            report["issues"].append({"attempt_id": attempt, "checkpoint_id": data.get("checkpoint_id"),
                                     "event_id": event, "reason": str(exc)})
    return report


def abandon(store, db, record, *, attempts=None):
    """Settle writes whose owners have exited without committing."""
    pending = dict(record.get("pending_checkpoints", {}))
    abandoned = pending.keys() if attempts is None else pending.keys() & attempts.keys()
    selected = {key: pending[key] for key in abandoned}
    if selected:
        try:
            if in_progress(store.root, {"id": record["id"], "pending_checkpoints": selected}):
                raise OSError("Accepted checkpoint writes are still in progress")
        except (OSError, ValueError) as exc:
            raise ExperimentError("checkpoint_outcome_unknown", str(exc), run_id=record["id"],
                                  attempts=list(selected)) from exc
        for attempt, details in selected.items():
            publication = _publication(db, record["id"], details["checkpoint_id"])
            artifact = db.execute("SELECT 1 FROM artifacts WHERE id=?", (details["checkpoint_id"],)).fetchone()
            result = db.execute("SELECT 1 FROM requests WHERE scope=? AND request_id=?",
                                ("checkpoint-result:" + record["id"], details.get("request_id"))).fetchone()
            if publication or artifact or result:
                raise ExperimentError("checkpoint_outcome_unknown", "Pending checkpoint also has a publication",
                                      run_id=record["id"], checkpoint_id=details["checkpoint_id"], attempt_id=attempt)
            store.event(db, record["id"], "checkpoint_failed",
                        {**details, "accepted": True, "reason": "Checkpoint writer exited before publication"})
            del pending[attempt]
        store.update_run(db, record["id"], pending_checkpoints=pending)
