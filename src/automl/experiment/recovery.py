"""Select a recoverable state within the last run that actually started training."""
from automl.dataset import usage

from .errors import ExperimentError
from .state import decode_states


def _require(condition, message):
    if not condition:
        raise ExperimentError("invalid_request", message)


def recovery_point(store, db, run, *, excluded=None, explicit=None):
    try:
        validate_lineage(store, db, run)
    except (KeyError, TypeError, ValueError) as exc:
        raise ExperimentError("invalid_request", f"Invalid resume lineage: {exc}", run_id=run["id"]) from exc
    if explicit is not None:
        item = store.artifacts.get(db, explicit)
        _require(item["run_id"] == run["id"], "Checkpoint does not belong to the last training run")
        store.artifacts.validate(db, item)
        return item
    if run.get("mode") == "resume" and run["status"] in {"failed", "interrupted"}:
        published = db.execute(
            "SELECT 1 FROM artifacts WHERE run_id=? AND kind='checkpoint' "
            "UNION ALL SELECT 1 FROM events WHERE run_id=? AND kind='checkpoint' LIMIT 1", (run["id"], run["id"])
        ).fetchone()
        if not published:
            try:
                return _resume_start(store, db, run, ())
            except (KeyError, TypeError, ValueError) as exc:
                raise ExperimentError("invalid_request", f"Invalid training start state: {exc}", run_id=run["id"]) from exc
    return store.artifacts.resolve(db, run["id"], excluded=excluded)


def _input(store, db, run):
    items = store.artifacts
    copied = items.get(db, run["input_checkpoint_artifact"])
    origin = items.get(db, run["resume_checkpoint"])
    _require(copied["kind"] == "input_checkpoint" and copied["run_id"] == run["id"]
             and origin["run_id"] == run["resume_from"] and run["initial_checkpoint"] == origin["id"]
             and copied["details"].get("checkpoint_id") == origin["id"]
             and copied["files"]["states"]["sha256"] == origin["files"]["states"]["sha256"],
             "Resume input provenance disagrees with its source")
    _require(origin["kind"] in {"checkpoint", "start_state"}, "Invalid origin for resumed training")
    return copied, origin


def validate_lineage(store, db, run):
    """A run's local usage range extends the committed range it inherited."""
    while run.get("mode") == "resume":
        _, origin = _input(store, db, run)
        parent = store.run(db, origin["run_id"])
        _require(parent["branch"] == run["branch"] and parent["sequence"] < run["sequence"],
                 "Invalid branch or order in resume lineage")
        if origin["kind"] == "checkpoint":
            usage.validate_commit(db, parent["id"], origin["id"], origin["details"])
        else:
            _require(_resume_start(store, db, parent, ())["id"] == origin["id"], "Resume start lineage disagrees")
        run = parent


def _resume_start(store, db, run, seen):
    """Verify the independent training start and the accepted input it restored."""
    _require(run["id"] not in seen, "Cycle in resume start lineage")
    items = store.artifacts
    copied, origin = _input(store, db, run)
    if origin["kind"] == "start_state":
        prior = _resume_start(store, db, store.run(db, origin["run_id"]), (*seen, run["id"]))
        _require(prior["id"] == origin["id"], "Resume start lineage disagrees")
    events = store._events(db, run["id"], kinds=("stage_changed", "start_state_saved"))
    starts = [e for e in events if e["kind"] == "stage_changed" and
              e["payload"].get("stage") == "train" and e["payload"].get("status") == "running"]
    _require(len(starts) == 1, "Missing or ambiguous training start")
    saved = [e["payload"] for e in events if e["kind"] == "start_state_saved"
             and e["payload"].get("stage", "train") == "train" and e["id"] < starts[0]["id"]]
    _require(len(saved) == 1, "Missing or ambiguous training start state")
    item = items.get(db, saved[0]["artifact_id"])
    _require(item["run_id"] == run["id"] and item["kind"] == "start_state"
             and item["details"].get("source_artifact", copied["id"]) == copied["id"],
             "Invalid training start-state owner or source")
    digest = item["files"]["states"]["sha256"]
    _require(saved[0].get("states_sha256", digest) == item["details"].get("states_sha256", digest) == digest,
             "Start-state checksum disagrees with publication")
    before = decode_states(items.read(db, copied["id"], "states"))
    state = decode_states(items.read(db, item["id"], "states"))
    _require(state["progress"] == saved[0]["progress"] == item["details"]["progress"] == before["progress"]
             and sorted(state["models"]) == sorted(before["models"]) == saved[0]["model_names"],
             "Training start state does not describe the restored checkpoint")
    for name, original in before["models"].items():
        if isinstance(original, dict):
            _require(original == state["models"][name], "Restored model differs from resume input")
    if isinstance(before["training"], dict):
        _require(before["training"] == state["training"], "Restored training state differs from resume input")
    if "states_sha256" not in saved[0]:
        _require(state == before, "Legacy start state differs from its verified resume input")
    return item

