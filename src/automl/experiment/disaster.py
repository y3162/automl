"""Administratively release an unconfirmed run after a verified storage fence."""

import hashlib
import json
import subprocess
from pathlib import Path
from uuid import uuid4

from . import engine
from .errors import ExperimentError
from .evaluations import fail_open_evaluations
from .recovery import recovery_point
from .store import ACTIVE, _json, _now


def _unverified(message, **details):
    return ExperimentError("isolation_unverified", message, **details)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def isolation_verifier(executable):
    """Use the deployment's trusted verifier and its JSON request/response protocol."""
    executable = Path(executable)
    if not executable.is_absolute():
        raise _unverified("Provide the absolute path to the deployment isolation verifier")

    def verify(challenge):
        try:
            result = subprocess.run([str(executable)], input=_json(challenge),
                                    capture_output=True, text=True, check=True, timeout=60)
            return json.loads(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise _unverified("Deployment isolation verifier did not confirm the fence",
                              verifier=str(executable)) from exc

    return verify


def _proof(verifier, challenge):
    if not callable(verifier):
        raise _unverified("A deployment isolation verifier is required")
    encoded_challenge = _json(challenge)
    try:
        verified = verifier(json.loads(encoded_challenge))
        valid = (_json(verified["challenge"]) == encoded_challenge
                 and verified["write_access_revoked"] is True and verified["permanent"] is True
                 and _text(verified["authority"]) and _text(verified["reference"]))
    except ExperimentError:
        raise
    except Exception as exc:
        raise _unverified("Deployment isolation verifier did not provide complete evidence") from exc
    if not valid:
        raise _unverified("Deployment isolation evidence does not match the writer and canonical targets")
    return {"authority": verified["authority"], "reference": verified["reference"],
            "write_access_revoked": True, "permanent": True,
            "challenge_id": challenge["challenge_id"],
            "challenge_sha256": hashlib.sha256(encoded_challenge.encode()).hexdigest()}


def _storage_target(path):
    if path.resolve() != path:
        raise ExperimentError("invalid_store", "Canonical recovery target is a symbolic link", path=str(path))
    try:
        info = path.stat()
    except FileNotFoundError:
        return {"path": str(path), "filesystem_entry": None}
    if not path.is_dir():
        raise ExperimentError("invalid_store", "Canonical recovery target is not a directory", path=str(path))
    return {"path": str(path), "filesystem_entry": {"device": info.st_dev, "inode": info.st_ino}}


def _snapshot(store, db, run_id, checkpoint_id):
    run = store.run(db, run_id)
    observed = engine._observed(store, run)
    if run["status"] not in ACTIVE or observed["status"] not in ACTIVE or observed["state_confirmed"]:
        raise ExperimentError("recovery_not_needed", "Run does not have an unconfirmed active writer",
                              run_id=run_id, status=observed["status"])
    if not _text(run.get("execution_host")):
        raise _unverified("Cannot identify the execution host to fence", run_id=run_id)
    owner = store.last_training(db, run["branch"])
    if not owner or not owner.get("trainer_supports_resume"):
        raise ExperimentError("recovery_source_unverified", "Branch has no resumable training history",
                              run_id=run_id, branch=run["branch"])
    try:
        point = recovery_point(store, db, owner, explicit=checkpoint_id, new_branch=True)
        checkpoint_sha256 = point["files"]["states"]["sha256"]
        source_id, manifest_sha256 = owner["source_id"], owner["manifest_sha256"]
        if not all(map(_text, (checkpoint_sha256, source_id, manifest_sha256))) or run.get("ended_at") is not None:
            raise ValueError("Recovery source is missing accepted identities or has a conflicting end time")
    except (ExperimentError, OSError, KeyError, TypeError, ValueError) as exc:
        raise ExperimentError("recovery_source_unverified", "Cannot validate the chosen recovery checkpoint",
                              run_id=run_id, checkpoint_id=checkpoint_id, reason=str(exc)) from exc
    project = db.execute("SELECT project_id FROM store_identity WHERE singleton=1").fetchone()[0]
    source = {"project_id": project, "history_head": store._project_head(db),
              "checkpoint_run_id": owner["id"], "checkpoint_id": point["id"],
              "checkpoint_sha256": checkpoint_sha256, "source_id": source_id, "manifest_sha256": manifest_sha256}
    writer = {key: run.get(key) for key in ("execution_host", "launcher_process", "monitor_process",
                                           "recorder_process", "worker_process")}
    scope = {"run_id": run_id, "branch_id": run["branch"], "previous_status": run["status"],
             "writer": writer, "recovery_source": source,
             "canonical_targets": {name: _storage_target(target) for name, target in
                                   (("store", store.root), ("datasets", store.root / "datasets"),
                                    ("dataset_catalogs", store.root / "dataset_catalogs"))}}
    return run, owner, point, scope


def recover(experiment, run, *, checkpoint, reason, verify_isolation, request_id=None):
    """Record a fenced logical cut-off without claiming the old worker exited."""
    if not all(map(_text, (run, checkpoint, reason))):
        raise ExperimentError("invalid_request", "Recovery requires a run, concrete checkpoint and reason")
    store = experiment.store
    if store.read_only:
        raise ExperimentError("invalid_request", "The experiment was opened read-only")
    args = {"run": run, "checkpoint": checkpoint, "reason": reason}
    with store.transaction() as db:
        previous = store.request(db, request_id, "recover", args)
        if previous is not None:
            return previous
        _, owner, point, scope = _snapshot(store, db, run, checkpoint)

    proof = _proof(verify_isolation, {"protocol": 1, "challenge_id": uuid4().hex, "scope": scope})
    report = experiment.verify()
    if report["issues"] or report.get("pending_deletions"):
        raise ExperimentError("recovery_source_unverified", "Canonical recovery source is inconsistent", report=report)
    try:
        experiment._verify_resume_checkpoint(owner, point)
    except (ExperimentError, OSError, ValueError, TypeError) as exc:
        raise ExperimentError("recovery_source_unverified", "Cannot restore the chosen recovery checkpoint",
                              run_id=run, checkpoint_id=checkpoint, reason=str(exc)) from exc

    with store.transaction(write=True) as db:
        previous = store.request(db, request_id, "recover", args)
        if previous is not None:
            return previous
        record, _, _, current_scope = _snapshot(store, db, run, checkpoint)
        if current_scope != scope:
            raise ExperimentError("recovery_source_changed", "Recovery source changed during verification", run_id=run)
        release = {"recovery_id": "DR" + uuid4().hex, "operation": "release_branch", "run_id": run,
                   "branch_id": scope["branch_id"], "previous_status": scope["previous_status"],
                   "writer": scope["writer"], "recovery_source": scope["recovery_source"],
                   "checkpoint_run_id": owner["id"], "checkpoint_id": checkpoint,
                   "released_at": _now(), "reason": reason, "isolation": proof}
        stage_reason = "Administrative cut-off: " + reason
        for stage, status in record["stages"].items():
            if status in ("pending", "running"):
                store.stage(db, run, stage, "interrupted", reason=stage_reason)
        fail_open_evaluations(store, db, run, stage_reason, state="interrupted")
        # The fence proves write exclusion. Keep any old read pins and private
        # save attempts whose owners' termination cannot be established.
        store.event(db, run, "disaster_recovery", release)
        store.update_run(db, run, status="interrupted", termination="admin_cut_off", termination_confirmed=False,
                         admin_recovery=release, released_at=release["released_at"], state_confirmed=True)
        store.receipt(db, request_id, "recover", args, release)
        return release


def verify_release(store, db, run):
    """Check administrative history against its source and the retained index."""
    events = store._events(db, run["id"], kinds=("disaster_recovery",))
    release = run.get("admin_recovery")
    if release is None and not events and run.get("termination") != "admin_cut_off":
        return
    if (len(events) != 1 or not isinstance(release, dict) or events[0]["payload"] != release
            or run["status"] != "interrupted" or run.get("termination") != "admin_cut_off"
            or run.get("termination_confirmed") is not False or run.get("ended_at") is not None
            or release["operation"] != "release_branch" or release["run_id"] != run["id"]
            or release["branch_id"] != run["branch"] or release["released_at"] != run.get("released_at")):
        raise ValueError("Administrative cut-off record disagrees with release history")
    source = release["recovery_source"]
    head = source["history_head"]
    evidence = release["isolation"]
    if (release["previous_status"] not in ACTIVE or not _text(release["reason"])
            or release["writer"]["execution_host"] != run.get("execution_host")
            or evidence["write_access_revoked"] is not True or evidence["permanent"] is not True
            or not all(_text(evidence[key]) for key in ("authority", "reference", "challenge_id", "challenge_sha256"))):
        raise ValueError("Administrative release has no complete isolation evidence")
    if (db.execute("SELECT project_id FROM store_identity WHERE singleton=1").fetchone()[0] != source["project_id"]
            or not db.execute("SELECT 1 FROM history_revisions WHERE sequence=? AND token=?",
                              (head["revision"], head["token"])).fetchone()):
        raise ValueError("Administrative release refers to unknown project history")
    point = store.artifacts.get(db, release["checkpoint_id"])
    owner = store.run(db, point["run_id"])
    if (point["kind"] != "checkpoint" or owner["branch"] != run["branch"] or owner["sequence"] > run["sequence"]
            or owner["id"] != release["checkpoint_run_id"] or owner["id"] != source["checkpoint_run_id"]
            or point["id"] != source["checkpoint_id"] or owner["source_id"] != source["source_id"]
            or owner["manifest_sha256"] != source["manifest_sha256"]
            or point["files"]["states"]["sha256"] != source["checkpoint_sha256"]):
        raise ValueError("Administrative release refers to an inconsistent recovery checkpoint")


def branch_release(store, db, training_run):
    """Read the current administrative choice for a branch's last training run."""
    row = db.execute("SELECT r.record FROM runs r WHERE r.branch=? AND r.sequence>=? "
                     "AND (json_extract(r.record,'$.termination')='admin_cut_off' "
                     "OR EXISTS(SELECT 1 FROM events e WHERE e.run_id=r.id AND e.kind='disaster_recovery')) "
                     "ORDER BY r.sequence DESC LIMIT 1",
                     (training_run["branch"], training_run["sequence"])).fetchone()
    if row is None:
        return None
    record = json.loads(row["record"])
    try:
        verify_release(store, db, record)
    except (ExperimentError, KeyError, TypeError, ValueError) as exc:
        raise ExperimentError("invalid_store", "Branch has inconsistent disaster recovery history",
                              branch=training_run["branch"], run_id=record["id"], reason=str(exc)) from exc
    return record["admin_recovery"]
