"""Find comparable TF-Locoformer validations on a concrete continuation path."""

import json
import math
from hashlib import sha256

from automl.experiment.state import json_bytes

from ._checkpoint import decode_checkpoint, load_training


REPLAY_LOG = "tf-locoformer/replay"


def replay_identity(settings, version_id):
    return {"dataset_version": version_id, "settings_sha256": sha256(json_bytes(settings)).hexdigest()}


def run_record(read, run_id):
    # The single-run read also loads the frozen source archive, including recipes.
    rows = read(record="runs", after=run_id - 1, through=run_id, limit=1).payload["runs"]
    if not rows:
        raise ValueError(f"run {run_id} does not exist")
    return rows[0]


def _replay_identity(read, run_id, checkpoints):
    # Published at startup before training can write per-update logs.
    for row in read(record="logs", run_id=run_id, limit=16).payload["logs"]:
        if row["name"] == REPLAY_LOG:
            record = read(record="log", log_id=row["log_id"])
            return json.loads(record.blobs[record.payload["digest"]])

    # Existing runs recorded these settings in the checkpoint's training state.
    for point in reversed(checkpoints):
        if point["state_digest"] is None:
            continue
        record = read(record="checkpoint", checkpoint_id=point["checkpoint_id"])
        states = decode_checkpoint(record)
        training = load_training(states["training"])
        return replay_identity(training["settings"], training["dataset_version"])
    return None


def validation_metrics(read, run_id, stage, *, checkpoints=None):
    """Read only completed calls in the requested stage, including their inputs."""
    calls = read(record="evaluation_calls", run_id=run_id).payload["evaluation_calls"]
    completed = {row["evaluation_call_id"] for row in calls
                 if row["stage"] == stage and row["outcome"] == "returned"}
    for evaluation in read(record="evaluations", run_id=run_id).payload["evaluations"]:
        checkpoint = evaluation["input_checkpoint_id"]
        if checkpoint is None or (checkpoints is not None and checkpoint not in checkpoints):
            continue
        aggregates = read(record="aggregates", evaluation_id=evaluation["evaluation_id"]).payload["aggregates"]
        for row in aggregates:
            value = row["value"]
            if (row["ordinal"] == 0 and row["evaluation_call_id"] in completed
                    and isinstance(value, dict) and value.get("split") == "valid"):
                yield evaluation, value


def _loss(value):
    # Store JSON encodes the Reporter's no-finite-contribution result as null.
    return math.nan if value is None else value


def validation_history(read, run_id, *, checkpoint_id=None, identity=None):
    """Return one validated point per epoch, in order along the continuation path."""
    visited, segments = set(), []
    while run_id is not None:
        if run_id in visited:
            raise ValueError(f"cycle in TF-Locoformer continuation at run {run_id}")
        visited.add(run_id)
        run = run_record(read, run_id)
        checkpoints = read(record="checkpoints", run_id=run_id).payload["checkpoints"]
        current_identity = _replay_identity(read, run_id, checkpoints)
        if current_identity is None or (identity is not None and current_identity != identity):
            break
        identity = current_identity
        if checkpoint_id is not None:
            boundary = next((row for row in checkpoints if row["checkpoint_id"] == checkpoint_id), None)
            if boundary is None:
                raise ValueError(f"checkpoint {checkpoint_id} does not belong to continuation source run {run_id}")
            checkpoints = [row for row in checkpoints if row["ordinal"] <= boundary["ordinal"]]

        validated = {row["checkpoint_id"]: row["progress"]["epoch"] for row in checkpoints
                     if row["progress"].get("phase") == "validation"}
        segment = {}
        for evaluation, metrics in validation_metrics(read, run_id, "train", checkpoints=validated):
            point = evaluation["input_checkpoint_id"]
            epoch = evaluation["ordinal"]
            if validated.get(point) == epoch:
                segment[epoch] = {**metrics, "checkpoint_id": point, "epoch": epoch}
        segments.append(segment)
        if run["link_kind"] != "continuation":
            break
        run_id, checkpoint_id = run["origin_run_id"], run["link_checkpoint_id"]

    # A child that resumes immediately before validation may score that epoch again.
    history = {epoch: row for segment in reversed(segments) for epoch, row in segment.items()}
    return dict(sorted(history.items()))


def rank_by_loss(rows):
    # Match Reporter stable sorting, including its treatment of a NaN epoch average.
    return sorted(rows, key=lambda row: _loss(row["loss"]))


def rank_by_si_snr(rows):
    return sorted(rows, key=lambda row: -_loss(row["si_snr"]))
