"""Commit evaluations and their facts within the writer's transaction."""

from .facts import require_sample
from .values import Error, digest_bytes, integer, invalid, json_text, nonempty, object_fields


INPUT_FIELDS = (
    "input_kind",
    "input_checkpoint_id",
    "input_version_id",
    "input_measurement_evaluation_id",
    "input_measurement_version_id",
    "input_measurement_sample_id",
)
_INPUT_REFERENCES = {
    "checkpoint": INPUT_FIELDS[1:2],
    "prediction": INPUT_FIELDS[2:3],
    "measurement": INPUT_FIELDS[3:],
}


def normalize_input(value):
    """Return all six input fields with one complete, kind-specific reference."""
    value = object_fields(value, "evaluation_input", required=("input_kind",),
                          optional=INPUT_FIELDS[1:])
    kind = nonempty(value["input_kind"], "input_kind")
    fields = _INPUT_REFERENCES.get(kind)
    if fields is None:
        raise invalid(f"Evaluation input kind {kind!r} is unsupported.")
    result = {field: value.get(field) for field in INPUT_FIELDS}
    for field in INPUT_FIELDS[1:]:
        if field in fields:
            if field in ("input_checkpoint_id", "input_measurement_evaluation_id"):
                integer(result[field], field, minimum=1)
            else:
                nonempty(result[field], field)
        elif result[field] is not None:
            raise invalid(f"{field} must be null for {kind} evaluation input.")
    return result


def checkpoint_input(checkpoint_id):
    return normalize_input({"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id})


def require_checkpoint(database, connection, checkpoint_id, *, run_id=None):
    """Verify that the selected checkpoint still has a valid state blob."""
    row = connection.execute(
        "SELECT run_id, state_digest FROM checkpoints WHERE id = ?", (checkpoint_id,),
    ).fetchone()
    if row is None:
        raise Error("not_found", f"Checkpoint {checkpoint_id} does not exist.")
    if run_id is not None and row["run_id"] != run_id:
        raise invalid(f"Checkpoint {checkpoint_id} was not created by run {run_id}.")
    if row["state_digest"] is None:
        raise invalid(f"Checkpoint {checkpoint_id} no longer has retained state.")
    database.read_blob(row["state_digest"], db=connection)
    return row


def _require_row(connection, query, parameters, detail):
    if connection.execute(query, parameters).fetchone() is None:
        raise Error("not_found", detail)


def _require_measurement(connection, evaluation_id, version_id, sample_id):
    _require_row(
        connection,
        "SELECT 1 FROM measurements WHERE evaluation_id = ? AND version_id = ? AND sample_id = ?",
        (evaluation_id, version_id, sample_id),
        f"Evaluation {evaluation_id} has no measurement for sample {sample_id!r} "
        f"in version {version_id!r}.",
    )


def validate_input(database, connection, normalized):
    """Check the target of a normalized evaluation input in this transaction."""
    kind = normalized["input_kind"]
    if kind == "checkpoint":
        require_checkpoint(database, connection, normalized["input_checkpoint_id"])
    elif kind == "prediction":
        version_id = normalized["input_version_id"]
        _require_row(
            connection, "SELECT 1 FROM versions WHERE version_id = ?", (version_id,),
            f"Version {version_id!r} does not exist.",
        )
    else:
        _require_measurement(connection, *(normalized[field] for field in INPUT_FIELDS[3:]))


def running_stage(connection, run_id):
    stages = connection.execute(
        """SELECT stages.* FROM stages JOIN runs ON runs.id = stages.run_id
           WHERE stages.run_id = ? AND runs.state = 'running' AND stages.state = 'running'""",
        (run_id,),
    ).fetchall()
    if len(stages) != 1 or stages[0]["kind"] not in ("train", "evaluate"):
        raise invalid(f"Run {run_id} must have exactly one running training or evaluation stage.")
    return stages[0]


def record_evaluation(database, connection, run_id, ordinal, *, checkpoint_id=None):
    integer(ordinal, "ordinal")
    stage = running_stage(connection, run_id)
    if stage["kind"] == "train":
        inputs = checkpoint_input(checkpoint_id)
    else:
        if checkpoint_id is not None:
            raise invalid("Omit checkpoint_id during the evaluation stage.")
        inputs = normalize_input({field: stage[field] for field in INPUT_FIELDS})

    row = connection.execute(
        "SELECT * FROM evaluations WHERE run_id = ? AND ordinal = ?", (run_id, ordinal),
    ).fetchone()
    if row is not None:
        if any(row[field] != inputs[field] for field in INPUT_FIELDS):
            raise invalid(f"Evaluation ordinal {ordinal} already has a different input.")
        return row["id"]

    if stage["kind"] == "train":
        require_checkpoint(database, connection, checkpoint_id, run_id=run_id)
    return connection.execute(
        """INSERT INTO evaluations (
               run_id, ordinal, input_kind, input_checkpoint_id, input_version_id,
               input_measurement_evaluation_id, input_measurement_version_id,
               input_measurement_sample_id
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, ordinal, *(inputs[field] for field in INPUT_FIELDS)),
    ).lastrowid


def _require_own_evaluation(connection, run_id, evaluation_id):
    integer(evaluation_id, "evaluation_id", minimum=1)
    running_stage(connection, run_id)
    owner = connection.execute(
        "SELECT run_id FROM evaluations WHERE id = ?", (evaluation_id,),
    ).fetchone()
    if owner is None:
        raise Error("not_found", f"Evaluation {evaluation_id} does not exist.")
    if owner["run_id"] != run_id:
        raise invalid(f"Evaluation {evaluation_id} does not belong to run {run_id}.")


def record_measurement(connection, run_id, evaluation_id, version_id, sample_id, value):
    _require_own_evaluation(connection, run_id, evaluation_id)
    nonempty(version_id, "version_id")
    nonempty(sample_id, "sample_id")
    value = json_text(value)
    key = (evaluation_id, version_id, sample_id)
    previous = connection.execute(
        "SELECT value FROM measurements WHERE evaluation_id = ? AND version_id = ? AND sample_id = ?",
        key,
    ).fetchone()
    if previous is not None:
        if previous["value"] != value:
            raise invalid("The measurement already has a different value.")
        return
    require_sample(connection, version_id, sample_id)
    connection.execute(
        "INSERT INTO measurements (evaluation_id, version_id, sample_id, value) VALUES (?, ?, ?, ?)",
        (*key, value),
    )


def _aggregate_inputs(inputs):
    if not isinstance(inputs, list):
        raise invalid("Aggregate inputs must be an array.")
    keys = set()
    for item in inputs:
        item = object_fields(item, "Aggregate input", required=("version_id", "sample_id"))
        key = (nonempty(item["version_id"], "version_id"), nonempty(item["sample_id"], "sample_id"))
        if key in keys:
            raise invalid("Aggregate inputs must refer to distinct measurements.")
        keys.add(key)
    return sorted(keys)


def record_aggregate(connection, run_id, evaluation_id, ordinal, value, inputs):
    _require_own_evaluation(connection, run_id, evaluation_id)
    integer(ordinal, "ordinal")
    value = json_text(value)
    inputs = _aggregate_inputs(inputs)
    key = (evaluation_id, ordinal)
    previous = connection.execute(
        "SELECT value FROM aggregates WHERE evaluation_id = ? AND ordinal = ?", key,
    ).fetchone()
    if previous is not None:
        previous_inputs = connection.execute(
            """SELECT version_id, sample_id FROM aggregate_inputs
               WHERE evaluation_id = ? AND ordinal = ? ORDER BY version_id, sample_id""",
            key,
        )
        if previous["value"] != value or [tuple(row) for row in previous_inputs] != inputs:
            raise invalid(f"Aggregate ordinal {ordinal} already has different content.")
        return
    for version_id, sample_id in inputs:
        _require_measurement(connection, evaluation_id, version_id, sample_id)
    connection.execute(
        "INSERT INTO aggregates (evaluation_id, ordinal, value) VALUES (?, ?, ?)", (*key, value),
    )
    connection.executemany(
        "INSERT INTO aggregate_inputs (evaluation_id, ordinal, version_id, sample_id) VALUES (?, ?, ?, ?)",
        ((*key, *reference) for reference in inputs),
    )


def record_evaluation_blob(database, connection, run_id, evaluation_id, name, content):
    _require_own_evaluation(connection, run_id, evaluation_id)
    nonempty(name, "name")
    digest = digest_bytes(content)
    key = (evaluation_id, name)
    previous = connection.execute(
        "SELECT digest FROM evaluation_blobs WHERE evaluation_id = ? AND name = ?", key,
    ).fetchone()
    if previous is not None:
        if previous["digest"] != digest:
            raise invalid(f"Evaluation blob {name!r} already has different content.")
        return digest
    database.put_blob(connection, content)
    connection.execute(
        "INSERT INTO evaluation_blobs (evaluation_id, name, digest) VALUES (?, ?, ?)", (*key, digest),
    )
    return digest
