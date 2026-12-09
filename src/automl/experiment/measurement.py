"""Commit evaluations and their facts within the writer's transaction."""

from .database import blob_digest
from .db_result import allocate_ids
from .facts import _REFERENCE_BATCH_SIZE, require_sample
from .lifecycle import now
from .values import Error, integer, invalid, json_text, nonempty, object_fields


_INPUT_REFERENCES = {
    "checkpoint": ("input_checkpoint_id",),
    "prediction": ("input_version_id",),
    "measurement": (
        "input_measurement_evaluation_id", "input_measurement_version_id", "input_measurement_sample_id",
    ),
    "evaluation_blob": ("input_blob_evaluation_id", "input_blob_name"),
}
INPUT_FIELDS = ("input_kind", *(field for fields in _INPUT_REFERENCES.values() for field in fields))
_INPUT_INTEGER_FIELDS = {"input_checkpoint_id", "input_measurement_evaluation_id", "input_blob_evaluation_id"}


def normalize_input(value):
    """Return the normalized input fields with one complete, kind-specific reference."""
    value = object_fields(value, "evaluation_input", required=("input_kind",),
                          optional=INPUT_FIELDS[1:])
    kind = nonempty(value["input_kind"], "input_kind")
    fields = _INPUT_REFERENCES.get(kind)
    if fields is None:
        raise invalid(f"Evaluation input kind {kind!r} is unsupported.")
    result = {field: value.get(field) for field in INPUT_FIELDS}
    for field in INPUT_FIELDS[1:]:
        if field in fields:
            if field in _INPUT_INTEGER_FIELDS:
                integer(result[field], field, minimum=1)
            else:
                nonempty(result[field], field)
        elif result[field] is not None:
            raise invalid(f"{field} must be null for {kind} evaluation input.")
    return result


def checkpoint_input(checkpoint_id):
    return normalize_input({"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id})


def require_checkpoint(database, connection, checkpoint_id, *, run_id=None, observed_blobs=None):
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
    database.require_blob(connection, row["state_digest"], observed_blobs=observed_blobs)
    return row


def _require_row(connection, query, parameters, detail):
    row = connection.execute(query, parameters).fetchone()
    if row is None:
        raise Error("not_found", detail)
    return row


def _require_measurement(connection, evaluation_id, version_id, sample_id):
    _require_row(
        connection,
        "SELECT 1 FROM measurements WHERE evaluation_id = ? AND version_id = ? AND sample_id = ?",
        (evaluation_id, version_id, sample_id),
        f"Evaluation {evaluation_id} has no measurement for sample {sample_id!r} "
        f"in version {version_id!r}.",
    )


def validate_input(database, connection, normalized, *, observed_blobs=None):
    """Check the target of a normalized evaluation input in this transaction."""
    kind = normalized["input_kind"]
    if kind == "checkpoint":
        require_checkpoint(database, connection, normalized["input_checkpoint_id"], observed_blobs=observed_blobs)
    elif kind == "prediction":
        version_id = normalized["input_version_id"]
        _require_row(
            connection, "SELECT 1 FROM versions WHERE version_id = ?", (version_id,),
            f"Version {version_id!r} does not exist.",
        )
    elif kind == "measurement":
        _require_measurement(connection, *(normalized[field] for field in _INPUT_REFERENCES[kind]))
    else:
        evaluation_id, name = (normalized[field] for field in _INPUT_REFERENCES[kind])
        output = _require_row(
            connection, "SELECT digest FROM evaluation_blobs WHERE evaluation_id = ? AND name = ?",
            (evaluation_id, name), f"Evaluation {evaluation_id} has no named output {name!r}.",
        )
        database.require_blob(connection, output["digest"], observed_blobs=observed_blobs)


def running_stage(connection, run_id):
    stages = connection.execute(
        """SELECT stages.* FROM stages JOIN runs ON runs.id = stages.run_id
           WHERE stages.run_id = ? AND runs.state = 'running' AND stages.state = 'running'""",
        (run_id,),
    ).fetchall()
    if len(stages) != 1 or stages[0]["kind"] not in ("train", "evaluate"):
        raise invalid(f"Run {run_id} must have exactly one running training or evaluation stage.")
    return stages[0]


def start_evaluation_call(connection, run_id, component_name):
    stage = running_stage(connection, run_id)["kind"]
    nonempty(component_name, "component_name")
    component = connection.execute(
        "SELECT role FROM components WHERE run_id = ? AND name = ?",
        (run_id, component_name),
    ).fetchone()
    roles = {"evaluator", "trainer"} if stage == "train" else {"evaluator"}
    if component is None or component["role"] not in roles:
        raise invalid(f"Component {component_name!r} cannot evaluate during the {stage} stage.")
    call_id = allocate_ids(connection, "evaluation_calls")
    connection.execute(
        """INSERT INTO evaluation_calls (id, run_id, stage, component_name, started_at, outcome)
           VALUES (?, ?, ?, ?, ?, 'unconfirmed')""",
        (call_id, run_id, stage, component_name, now()),
    )
    return call_id


def _require_open_call(connection, run_id, evaluation_call_id):
    if evaluation_call_id is None:
        raise invalid("Evaluation output requires an evaluator call.")
    integer(evaluation_call_id, "evaluation_call_id", minimum=1)
    stage = running_stage(connection, run_id)["kind"]
    row = connection.execute(
        """SELECT 1 FROM evaluation_calls
           WHERE id = ? AND run_id = ? AND stage = ? AND outcome = 'unconfirmed'""",
        (evaluation_call_id, run_id, stage),
    ).fetchone()
    if row is None:
        raise invalid(f"Evaluation call {evaluation_call_id} is not open in run {run_id}'s current stage.")


def finish_evaluation_call(connection, run_id, evaluation_call_id, *, exception_type=None,
                           exception_message=None):
    _require_open_call(connection, run_id, evaluation_call_id)
    outcome = "returned"
    if exception_type is not None or exception_message is not None:
        nonempty(exception_type, "exception_type")
        if not isinstance(exception_message, str):
            raise invalid("An evaluator exception message must be a string.")
        outcome = "raised"
    connection.execute(
        """UPDATE evaluation_calls
           SET finished_at = ?, outcome = ?, exception_type = ?, exception_message = ?
           WHERE id = ?""",
        (now(), outcome, exception_type, exception_message, evaluation_call_id),
    )


def record_evaluation(database, connection, run_id, ordinal, *, checkpoint_id=None, observed_blobs=None):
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
        require_checkpoint(database, connection, checkpoint_id, run_id=run_id, observed_blobs=observed_blobs)
    fields = ", ".join(INPUT_FIELDS)
    placeholders = ", ".join("?" for _ in INPUT_FIELDS)
    evaluation_id = allocate_ids(connection, "evaluations")
    connection.execute(
        f"INSERT INTO evaluations (id, run_id, ordinal, {fields}) VALUES (?, ?, ?, {placeholders})",
        (evaluation_id, run_id, ordinal, *(inputs[field] for field in INPUT_FIELDS)),
    )
    return evaluation_id


def _require_own_evaluation(connection, run_id, evaluation_id, evaluation_call_id):
    integer(evaluation_id, "evaluation_id", minimum=1)
    _require_open_call(connection, run_id, evaluation_call_id)
    owner = connection.execute(
        "SELECT run_id FROM evaluations WHERE id = ?", (evaluation_id,),
    ).fetchone()
    if owner is None:
        raise Error("not_found", f"Evaluation {evaluation_id} does not exist.")
    if owner["run_id"] != run_id:
        raise invalid(f"Evaluation {evaluation_id} does not belong to run {run_id}.")


def record_measurement(connection, run_id, evaluation_id, version_id, sample_id, value, *, evaluation_call_id):
    _require_own_evaluation(connection, run_id, evaluation_id, evaluation_call_id)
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
        """INSERT INTO measurements (commit_order, evaluation_id, version_id, sample_id, value, evaluation_call_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (allocate_ids(connection, "measurements"), *key, value, evaluation_call_id),
    )


def _aggregate_inputs(inputs, evaluation_id):
    if not isinstance(inputs, list):
        raise invalid("Aggregate inputs must be an array.")
    keys = set()
    for item in inputs:
        item = object_fields(item, "Aggregate input", required=("version_id", "sample_id"),
                             optional=("evaluation_id",))
        key = (
            integer(item.get("evaluation_id", evaluation_id), "Input evaluation_id", minimum=1),
            nonempty(item["version_id"], "version_id"),
            nonempty(item["sample_id"], "sample_id"),
        )
        if key in keys:
            raise invalid("Aggregate inputs must refer to distinct measurements.")
        keys.add(key)
    return sorted(keys)


def _require_measurement_inputs(connection, inputs):
    for start in range(0, len(inputs), _REFERENCE_BATCH_SIZE):
        missing = connection.execute(
            """WITH refs AS (
                   SELECT unnest(?::BIGINT[]) AS evaluation_id, unnest(?::VARCHAR[]) AS version_id,
                          unnest(?::VARCHAR[]) AS sample_id
               )
               SELECT refs.evaluation_id, refs.version_id, refs.sample_id
               FROM refs ANTI JOIN measurements USING (evaluation_id, version_id, sample_id)
               ORDER BY evaluation_id, version_id, sample_id LIMIT 1""",
            tuple(zip(*inputs[start:start + _REFERENCE_BATCH_SIZE], strict=True)),
        ).fetchone()
        if missing is not None:
            _require_measurement(connection, *missing)


def record_aggregate(connection, run_id, evaluation_id, ordinal, value, inputs, *, evaluation_call_id):
    _require_own_evaluation(connection, run_id, evaluation_id, evaluation_call_id)
    integer(ordinal, "ordinal")
    value = json_text(value)
    inputs = _aggregate_inputs(inputs, evaluation_id)
    key = (evaluation_id, ordinal)
    previous = connection.execute(
        "SELECT value FROM aggregates WHERE evaluation_id = ? AND ordinal = ?", key,
    ).fetchone()
    if previous is not None:
        previous_inputs = connection.execute(
            """SELECT measurement_evaluation_id, version_id, sample_id FROM aggregate_inputs
               WHERE evaluation_id = ? AND ordinal = ? ORDER BY measurement_evaluation_id, version_id, sample_id""",
            key,
        )
        if previous["value"] != value or [tuple(row) for row in previous_inputs] != inputs:
            raise invalid(f"Aggregate ordinal {ordinal} already has different content.")
        return
    _require_measurement_inputs(connection, inputs)
    connection.execute(
        "INSERT INTO aggregates (commit_order, evaluation_id, ordinal, value, evaluation_call_id) VALUES (?, ?, ?, ?, ?)",
        (allocate_ids(connection, "aggregates"), *key, value, evaluation_call_id),
    )
    first_input = allocate_ids(connection, "aggregate_inputs", len(inputs))
    connection.executemany(
        """INSERT INTO aggregate_inputs (commit_order, evaluation_id, ordinal, measurement_evaluation_id,
                                        version_id, sample_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        ((order, *key, *reference) for order, reference in enumerate(inputs, first_input)),
    )


def record_evaluation_blob(
    database, connection, run_id, evaluation_id, name, content, *, evaluation_call_id, observed_blobs=None,
):
    _require_own_evaluation(connection, run_id, evaluation_id, evaluation_call_id)
    nonempty(name, "name")
    digest = blob_digest(content, "Blob content")
    key = (evaluation_id, name)
    previous = connection.execute(
        "SELECT digest FROM evaluation_blobs WHERE evaluation_id = ? AND name = ?", key,
    ).fetchone()
    if previous is not None:
        if previous["digest"] != digest:
            raise invalid(f"Evaluation blob {name!r} already has different content.")
        database.require_blob(connection, digest, observed_blobs=observed_blobs)
        return digest
    database.put_blob(connection, content, observed_blobs=observed_blobs)
    connection.execute(
        "INSERT INTO evaluation_blobs (commit_order, evaluation_id, name, digest, evaluation_call_id) VALUES (?, ?, ?, ?, ?)",
        (allocate_ids(connection, "evaluation_blobs"), *key, digest, evaluation_call_id),
    )
    return digest
