"""Select a recoverable state within the last run that actually started training."""
from .errors import ExperimentError
from .state import decode_states


def _require(condition, message):
    if not condition:
        raise ExperimentError("invalid_request", message)


def recovery_point(store, db, run, *, excluded=None, explicit=None, new_branch=False):
    try:
        validate_lineage(store, db, run)
    except (KeyError, TypeError, ValueError) as exc:
        raise ExperimentError("invalid_request", f"Invalid resume lineage: {exc}", run_id=run["id"]) from exc
    administrative = run.get("admin_recovery") if not new_branch else None
    if administrative:
        chosen = administrative["checkpoint_id"]
        _require(administrative["checkpoint_run_id"] == run["id"], "Recovery checkpoint has a different owner")
        _require(explicit is None or explicit == chosen, "Recovery requires the administratively chosen checkpoint")
        item = store.artifacts.get(db, chosen)
        _require(item["run_id"] == run["id"], "Recovery checkpoint has a different owner")
        store.artifacts.validate(db, item)
        return item
    if explicit is not None:
        item = store.artifacts.get(db, explicit)
        _require(item["run_id"] == run["id"], "Checkpoint does not belong to the selected training run")
        if item["kind"] == "checkpoint":
            store.artifacts.validate(db, item)
            if new_branch:
                return item
        else:
            _require(not new_branch and item["kind"] == "start_state",
                     "A new branch requires a published checkpoint")
    if _only_resume_start(db, run):
        try:
            return _resume_start(store, db, run)
        except (KeyError, TypeError, ValueError) as exc:
            raise ExperimentError("invalid_request", f"Invalid training start state: {exc}", run_id=run["id"]) from exc
    return store.artifacts.resolve(db, run["id"], excluded=excluded)


def _only_resume_start(db, run):
    return run.get("mode") == "resume" and run["status"] in {"failed", "interrupted"} and not db.execute(
        "SELECT 1 FROM artifacts WHERE run_id=? AND kind='checkpoint' "
        "UNION ALL SELECT 1 FROM events WHERE run_id=? AND kind='checkpoint' LIMIT 1", (run["id"], run["id"]),
    ).fetchone()


def with_branch_release(store, db, run):
    """Apply the branch's administrative checkpoint choice to its current recovery source."""
    from .disaster import branch_release

    current = store.last_training(db, run["branch"])
    if current is not None and current["id"] == run["id"]:
        release = branch_release(store, db, run)
        if release is not None:
            return {**run, "admin_recovery": release}
    return run


def describe_resume_candidate(store, db, run):
    """Project the cheap candidate facts in a status response without restoring."""
    record = {key: value for key, value in run.items()
              if key not in {"resume_checkpoint_available", "resume_reason", "resume_availability"}}
    if run["status"] in {"running", "accepted"} or not run.get("training_started"):
        return record
    try:
        run = with_branch_release(store, db, run)
    except ExperimentError as exc:
        return {**record, "resume_reason": exc.message,
                "resume_availability": {"state": "unusable", "reason": exc.message}}
    candidate = None
    reason = "No usable checkpoint remains"
    if run.get("trainer_supports_resume") is False:
        reason = "The trainer does not support resuming training"
    else:
        parameters = [run["id"]]
        if administrative := run.get("admin_recovery"):
            condition = "kind='checkpoint' AND checkpoint_state='retained' AND id=?"
            parameters.append(administrative["checkpoint_id"])
        elif _only_resume_start(db, run):
            condition = "kind='start_state' AND json_valid(details) AND json_extract(details,'$.stage')='train'"
        else:
            condition = "kind='checkpoint' AND checkpoint_state='retained'"
        candidate = db.execute(f"SELECT id FROM artifacts WHERE run_id=? AND {condition} "
                               "ORDER BY training_order DESC,rowid DESC LIMIT 1", parameters).fetchone()
    if candidate:
        record["resume_availability"] = {"state": "candidate_unverified", "checkpoint_id": candidate[0]}
    else:
        record["resume_availability"] = {"state": "unusable", "reason": reason}
        record["resume_reason"] = reason
    return record


def _input(store, db, run):
    copied, origin = store.artifacts.checkpoint_input(db, run)
    _require(origin["id"] == run["resume_checkpoint"] and origin["run_id"] == run["resume_from"],
             "Resume input provenance disagrees with its source")
    return copied, origin


def validate_lineage(store, db, run):
    """A run's local usage range extends the committed range it inherited."""
    seen = set()
    while run.get("mode") == "resume":
        _require(run["id"] not in seen, "Cycle in resume lineage")
        seen.add(run["id"])
        _, origin = _input(store, db, run)
        parent = store.run(db, origin["run_id"])
        if run.get("new_branch"):
            branch = store.branch(db, run["branch"])
            _require(parent["branch"] != run["branch"] and run["sequence"] == 1
                     and branch["origin_checkpoint"] == origin["id"] and branch["origin_run"] == parent["id"],
                     "Full-state branch origin disagrees with its resume input")
        else:
            _require(parent["branch"] == run["branch"] and parent["sequence"] < run["sequence"],
                     "Invalid branch or order in resume lineage")
        if origin["kind"] == "start_state":
            _require(_resume_start(store, db, parent)["id"] == origin["id"], "Resume start lineage disagrees")
        run = parent


def _resume_start(store, db, run):
    """Verify this run's independent training start. validate_lineage walks its ancestors."""
    _require(run.get("mode") == "resume" and run["status"] in {"failed", "interrupted"},
             "Only a failed or interrupted resumed training can recover its start state")
    items = store.artifacts
    copied, _ = _input(store, db, run)
    events = store._events(db, run["id"], kinds=("stage_changed", "start_state_saved"))
    starts = [e for e in events if e["kind"] == "stage_changed" and
              e["payload"].get("stage") == "train" and e["payload"].get("status") == "running"]
    _require(len(starts) == 1, "Missing or ambiguous training start")
    saved = [e["payload"] for e in events if e["kind"] == "start_state_saved"
             and e["payload"].get("stage") == "train" and e["id"] < starts[0]["id"]]
    _require(len(saved) == 1, "Missing or ambiguous training start state")
    items.check_start(db, run, saved[0])
    item = items.get(db, saved[0]["artifact_id"])
    before = decode_states(items.read(db, copied["id"], "states"))
    state = decode_states(items.read(db, item["id"], "states"))
    _require(state["progress"] == saved[0]["progress"] == item["details"]["progress"] == before["progress"]
             and sorted(state["models"]) == sorted(before["models"]) == saved[0]["model_names"],
             "Training start state does not describe the restored checkpoint")
    # The restored components may have re-serialized their states. Validate
    # their independently published bytes using the saved task code at admission.
    return item

