"""Validation and database actions for status, stop, judgment, and state deletion."""

import math

from .db_result import allocate_ids
from .records import read_stages
from .values import ACTIVE, TERMINAL, Error, integer, invalid, nonempty, object_fields


_EVIDENCE_TABLES = {
    "run": "runs",
    "evaluation": "evaluations",
    "checkpoint": "checkpoints",
}


def normalize_run(**arguments):
    object_fields(arguments, "Run arguments", required=("run_id",))
    return {"run_id": integer(arguments["run_id"], "run_id", minimum=1)}


def normalize_wait(**arguments):
    object_fields(arguments, "Wait arguments", required=("run_id",), optional=("timeout",))
    timeout = arguments.get("timeout")
    if timeout is not None:
        if type(timeout) not in (int, float) or timeout < 0:
            raise invalid("timeout must be a finite nonnegative number or null.")
        if isinstance(timeout, float) and not math.isfinite(timeout):
            raise invalid("timeout must be a finite nonnegative number or null.")
    return {**normalize_run(run_id=arguments["run_id"]), "timeout": timeout}


def normalize_judge(**arguments):
    object_fields(arguments, "Judgment arguments", required=("body",),
                  optional=("corrects_id", "evidence"))
    body = arguments["body"]
    if not isinstance(body, str):
        raise invalid("body must be a string.")
    try:
        body.encode("utf-8")
    except UnicodeError as error:
        raise invalid("body must be valid UTF-8.") from error
    corrects_id = arguments.get("corrects_id")
    if corrects_id is not None:
        integer(corrects_id, "corrects_id", minimum=1)
    items = arguments.get("evidence", [])
    if not isinstance(items, list):
        raise invalid("evidence must be an array.")
    evidence = []
    seen = set()
    for item in items:
        object_fields(item, "Evidence item", required=("kind", "target_id"))
        kind = nonempty(item["kind"], "Evidence kind")
        if kind not in _EVIDENCE_TABLES:
            raise invalid("Evidence kind must be run, evaluation, or checkpoint.")
        target_id = integer(item["target_id"], "Evidence target_id", minimum=1)
        if (kind, target_id) in seen:
            raise invalid("evidence must contain each kind and target_id pair at most once.")
        seen.add((kind, target_id))
        evidence.append({"kind": kind, "target_id": target_id})
    evidence.sort(key=lambda item: (item["kind"], item["target_id"]))
    return {"body": body, "corrects_id": corrects_id, "evidence": evidence}


def normalize_delete(**arguments):
    object_fields(arguments, "Deletion arguments", required=("checkpoint_id",))
    return {"checkpoint_id": integer(arguments["checkpoint_id"], "checkpoint_id", minimum=1)}


def _run_status_row(db, run_id):
    row = db.execute(
        "SELECT id AS run_id, state, finished_at, stop_request_id FROM runs WHERE id = ?",
        (run_id,),
    ).fetchone()
    if row is None:
        raise Error("not_found", f"Run {run_id} does not exist.")
    return row


def status_payload(db, run_id):
    from .administration import recovery_request_id

    payload = dict(_run_status_row(db, run_id))
    recovery = recovery_request_id(db, run_id)
    if recovery is not None:
        payload["recovery_request_id"] = recovery
    payload["stages"] = [
        {field: stage[field] for field in ("kind", "state", "reason") if field in stage}
        for stage in read_stages(db, run_id)
    ]
    return payload


def _require_known_state(run_id, state):
    if state not in ACTIVE and state not in TERMINAL:
        raise invalid(f"Run {run_id} has unrecognized state {state!r}.")


def stop(db, request_id, arguments):
    run_id = arguments["run_id"]
    row = _run_status_row(db, run_id)
    state = row["state"]
    _require_known_state(run_id, state)
    if state in ACTIVE and row["stop_request_id"] is None:
        db.execute("UPDATE runs SET stop_request_id = ? WHERE id = ?", (request_id, run_id))
    return {"run_id": run_id}


def judge(db, request_id, arguments):
    corrects_id = arguments["corrects_id"]
    if corrects_id is not None and db.execute(
        "SELECT 1 FROM judgments WHERE id = ?", (corrects_id,)
    ).fetchone() is None:
        raise Error("not_found", f"Judgment {corrects_id} does not exist.")

    for item in arguments["evidence"]:
        kind, target_id = item["kind"], item["target_id"]
        table = _EVIDENCE_TABLES[kind]
        if db.execute(f"SELECT 1 FROM {table} WHERE id = ?", (target_id,)).fetchone() is None:
            raise Error("not_found", f"Evidence target {kind} {target_id} does not exist.")

    judgment_id = allocate_ids(db, "judgments")
    db.execute(
        "INSERT INTO judgments (id, body, corrects_id, request_id) VALUES (?, ?, ?, ?)",
        (judgment_id, arguments["body"], corrects_id, request_id),
    )
    db.executemany(
        "INSERT INTO judgment_evidence (judgment_id, kind, target_id) VALUES (?, ?, ?)",
        ((judgment_id, item["kind"], item["target_id"]) for item in arguments["evidence"]),
    )
    return {"judgment_id": judgment_id}


def _checkpoint_consumers(db, checkpoint_id):
    # A start receipt protects the accepted evaluation input during setup.
    return db.execute(
        """
        SELECT runs.id, runs.state
        FROM runs JOIN (
            SELECT id AS run_id FROM runs WHERE link_checkpoint_id = ?
            UNION
            SELECT run_id FROM initialization_inputs WHERE checkpoint_id = ?
            UNION
            SELECT run_id FROM evaluations WHERE input_checkpoint_id = ?
            UNION
            SELECT run_id FROM stages WHERE input_checkpoint_id = ?
            UNION
            SELECT accepted.id FROM runs AS accepted
            JOIN requests ON requests.request_id = accepted.start_request_id
            WHERE operation = 'start'
              AND json_extract(arguments, '$.evaluation_input.input_checkpoint_id') = to_json(?)
        ) AS consumers ON runs.id = consumers.run_id
        ORDER BY runs.id
        """,
        (checkpoint_id,) * 5,
    ).fetchall()


def delete_checkpoint_state(database, db, arguments, *, reconcile, observed_blobs):
    """Drop the state reference and persist the work needed after commit."""
    checkpoint_id = arguments["checkpoint_id"]
    row = db.execute("SELECT state_digest FROM checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
    if row is None:
        raise Error("not_found", f"Checkpoint {checkpoint_id} does not exist.")
    payload = {"checkpoint_id": checkpoint_id}
    digest = row["state_digest"]
    if digest is None:
        return payload

    from .administration import checkpoint_protector

    protector = checkpoint_protector(db, checkpoint_id)
    if protector is not None:
        raise invalid(f"Checkpoint {checkpoint_id} has an administrative protection from run {protector['run_id']}.")
    for run_id, state in _checkpoint_consumers(db, checkpoint_id):
        _require_known_state(run_id, state)
        if state in ACTIVE and reconcile(db, run_id) not in TERMINAL:
            raise invalid(f"Checkpoint {checkpoint_id} is protected by run {run_id}.")
    database.require_blob(db, digest, observed_blobs=observed_blobs)
    db.execute("UPDATE checkpoints SET state_digest = NULL WHERE id = ?", (checkpoint_id,))
    db.execute(
        "INSERT INTO blob_collection_queue (digest) VALUES (?) ON CONFLICT (digest) DO NOTHING",
        (digest,),
    )
    return payload
