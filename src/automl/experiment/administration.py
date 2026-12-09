"""Explicit recovery and independently managed run-owned protections."""

from collections import defaultdict
import os
import re
import socket

from automl.paths import store_path_digest

from . import lifecycle
from .database import RUN_CONTROL_VERSION, enable_run_control
from .db_result import allocate_ids
from .measurement import require_checkpoint
from .operations import status_payload
from .values import (
    ACTIVE, TERMINAL, Error, digest_bytes, digest_text, integer, invalid, json_text, nonempty,
    object_fields, stored_json,
)


_TARGET_FIELDS = ("store_id", "run_id", "launch_id", "revision")


def _launch(value):
    object_fields(value, "Launch identity", required=("run_id", "launch_id"))
    integer(value["run_id"], "run_id", minimum=1)
    if not isinstance(value["launch_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", value["launch_id"]):
        raise invalid("launch_id must be 32 lowercase hexadecimal digits.")
    return value.copy()


def _normalize(fields, *, required=(), optional=()):
    object_fields(
        fields, "Run control arguments", required=("target", "actor", "reason", *required),
        optional=("evidence", "isolated_legacy_launches", *optional),
    )
    target = fields["target"]
    object_fields(target, "Run control target", required=_TARGET_FIELDS)
    _launch({key: target[key] for key in ("run_id", "launch_id")})
    digest_text(target["store_id"], "target store_id")
    digest_text(target["revision"], "target revision")
    result = {**fields, "target": target.copy()}
    nonempty(fields["actor"], "actor")
    nonempty(fields["reason"], "reason")

    evidence = fields.get("evidence", [])
    if not isinstance(evidence, list):
        raise invalid("evidence must be an array of observations.")
    result["evidence"] = [nonempty(item, "Evidence observation") for item in evidence]

    isolated = fields.get("isolated_legacy_launches", [])
    if not isinstance(isolated, list):
        raise invalid("isolated_legacy_launches must be an array of launch identities.")
    launches = sorted((_launch(item) for item in isolated), key=lambda item: item["run_id"])
    if len({item["run_id"] for item in launches}) != len(launches):
        raise invalid("Specify each isolated legacy run once.")
    if launches and not evidence:
        raise invalid("Record evidence for the declared isolation of the legacy launches.")
    result["isolated_legacy_launches"] = launches
    return result


def _boolean(arguments, field, default):
    value = arguments.get(field, default)
    if type(value) is not bool:
        raise invalid(f"{field} must be a boolean.")
    return value


def _checkpoint_ids(arguments):
    values = arguments.get("checkpoint_ids", [])
    if not isinstance(values, list):
        raise invalid("checkpoint_ids must be an array of checkpoint IDs.")
    checkpoint_ids = sorted(integer(value, "checkpoint_id", minimum=1) for value in values)
    if len(set(checkpoint_ids)) != len(checkpoint_ids):
        raise invalid("Specify each checkpoint ID once.")
    return checkpoint_ids


def normalize_recover_run(**fields):
    arguments = _normalize(
        fields, required=("decision",),
        optional=("retain_input_protections", "retain_continuation", "capture_output"),
    )
    nonempty(arguments["decision"], "decision")
    for field in ("retain_input_protections", "retain_continuation", "capture_output"):
        arguments[field] = _boolean(arguments, field, True)
    return arguments


def normalize_protect_checkpoints(**fields):
    arguments = _normalize(fields, required=("checkpoint_ids",))
    arguments["checkpoint_ids"] = _checkpoint_ids(arguments)
    if not arguments["checkpoint_ids"]:
        raise invalid("Specify at least one checkpoint to protect.")
    return arguments


def normalize_release_protection(**fields):
    arguments = _normalize(fields, optional=("checkpoint_ids", "release_continuation"))
    arguments["checkpoint_ids"] = _checkpoint_ids(arguments)
    arguments["release_continuation"] = _boolean(arguments, "release_continuation", False)
    if not (arguments["checkpoint_ids"] or arguments["release_continuation"]):
        raise invalid("Specify the checkpoint protections or continuation reservation to release.")
    return arguments


NORMALIZE = {
    "recover_run": normalize_recover_run,
    "protect_checkpoints": normalize_protect_checkpoints,
    "release_protection": normalize_release_protection,
}


def _store_identity(db):
    identity = [db.project_id, store_path_digest(db.store_root), *db.database_identity]
    return digest_bytes(json_text(identity).encode("utf-8"), "Store identity")


def _run(db, run_id):
    row = db.execute(
        "SELECT id, launch_id, state, link_kind, link_checkpoint_id FROM runs WHERE id = ?", (run_id,),
    ).fetchone()
    if row is None:
        raise Error("not_found", f"Run {run_id} does not exist.")
    return row


def require_identity(db, target):
    """Bind the mutation and its replay to one Store location and launch."""
    if target["store_id"] != _store_identity(db):
        raise Error("target_changed", "The target was inspected in a different Store location or file.")
    run = _run(db, target["run_id"])
    if target["launch_id"] != run["launch_id"]:
        raise Error("target_changed", "The target launch differs from the launch recorded in this Store.")
    return run


def _execution_protections(db, run_id):
    # Union the same input sources that are checked when deleting a checkpoint.
    return db.execute(
        """
        SELECT link_checkpoint_id AS checkpoint_id, 'continuation' AS reason
          FROM runs WHERE id = ? AND link_checkpoint_id IS NOT NULL
        UNION
        SELECT checkpoint_id, 'initialization' FROM initialization_inputs WHERE run_id = ?
        UNION
        SELECT input_checkpoint_id, 'evaluation_record' FROM evaluations
          WHERE run_id = ? AND input_checkpoint_id IS NOT NULL
        UNION
        SELECT input_checkpoint_id, 'evaluation_stage' FROM stages
          WHERE run_id = ? AND input_checkpoint_id IS NOT NULL
        UNION
        SELECT CAST(json_extract_string(arguments, '$.evaluation_input.input_checkpoint_id') AS BIGINT),
               'accepted_evaluation'
          FROM runs JOIN requests ON runs.start_request_id = requests.request_id
          WHERE runs.id = ? AND operation = 'start'
            AND json_extract_string(arguments, '$.evaluation_input.input_checkpoint_id') IS NOT NULL
        ORDER BY checkpoint_id, reason
        """,
        (run_id,) * 5,
    )


def recovery_request_id(db, run_id):
    if db.schema_version != RUN_CONTROL_VERSION:
        return None
    row = db.execute(
        "SELECT request_id FROM run_control_operations WHERE run_id=? AND operation='recover_run'", (run_id,),
    ).fetchone()
    return row["request_id"] if row is not None else None


def checkpoint_protector(db, checkpoint_id):
    if db.schema_version != RUN_CONTROL_VERSION:
        return None
    return db.execute(
        "SELECT run_id FROM checkpoint_protections WHERE checkpoint_id=? ORDER BY run_id LIMIT 1", (checkpoint_id,),
    ).fetchone()


def continuation_holder(db, checkpoint_id):
    if db.schema_version != RUN_CONTROL_VERSION:
        return None
    return db.execute(
        "SELECT run_id FROM continuation_reservations WHERE checkpoint_id=?", (checkpoint_id,),
    ).fetchone()


def _snapshot(db, run):
    run_id = run["id"]
    if run["state"] not in (*ACTIVE, *TERMINAL):
        raise invalid(f"Run {run_id} has unrecognized state {run['state']!r}.")
    execution = defaultdict(list)
    if run["state"] in ACTIVE:
        for checkpoint_id, reason in _execution_protections(db, run_id):
            execution[checkpoint_id].append(reason)

    operator_holds = {}
    reservation = None
    revision = None
    if db.schema_version == RUN_CONTROL_VERSION:
        operator_holds = dict(db.execute(
            """SELECT checkpoint_id, request_id FROM checkpoint_protections
               JOIN run_control_operations ON run_control_operations.id = checkpoint_protections.operation_id
               WHERE checkpoint_protections.run_id = ?""",
            (run_id,),
        ))
        reservation = db.execute(
            """SELECT checkpoint_id, request_id FROM continuation_reservations
               JOIN run_control_operations ON run_control_operations.id = continuation_reservations.operation_id
               WHERE continuation_reservations.run_id = ?""",
            (run_id,),
        ).fetchone()
        revision = db.execute(
            "SELECT max(id) FROM run_control_operations WHERE run_id=?", (run_id,),
        ).fetchone()[0]
    continuation = None
    if run["link_kind"] == "continuation":
        continuation = {
            "checkpoint_id": run["link_checkpoint_id"],
            "held_by_execution": run["state"] in ACTIVE,
            "operator_request_id": reservation["request_id"] if reservation is not None else None,
        }

    return {
        "last_operation_id": revision,
        "status": status_payload(db, run_id),
        "checkpoint_protections": [
            {"checkpoint_id": checkpoint_id, "execution_reasons": execution[checkpoint_id],
             "operator_request_id": operator_holds.get(checkpoint_id)}
            for checkpoint_id in sorted(operator_holds.keys() | execution.keys())
        ],
        "continuation": continuation,
    }


def _revision(snapshot):
    return digest_bytes(json_text(snapshot).encode("utf-8"), "Run control state")


def inspect_run(db, run_id):
    run = _run(db, run_id)
    snapshot = _snapshot(db, run)
    return {
        "target": {
            "store_id": _store_identity(db), "run_id": run_id, "launch_id": run["launch_id"],
            "revision": _revision(snapshot),
        },
        "project_id": db.project_id,
        "schema_version": db.schema_version,
        "liveness": lifecycle.writer_observation(db.store_root, run_id, run["launch_id"]),
        **snapshot,
    }


def history(db, run_id, arguments):
    _run(db, run_id)
    head, next_after = 0, None
    results = []
    if db.schema_version == RUN_CONTROL_VERSION:
        through = arguments.get("through")
        if through is None:
            through = 2**63 - 1
        head = db.execute(
            "SELECT coalesce(max(id), 0) FROM run_control_operations WHERE run_id=? AND id<=?",
            (run_id, through),
        ).fetchone()[0]
        rows = db.execute(
            """SELECT id, result FROM run_control_operations
               JOIN requests USING (request_id) WHERE run_id=? AND id>? AND id<=?
               ORDER BY id LIMIT ?""",
            (run_id, arguments.get("after", 0), head, arguments.get("limit")),
        ).fetchall()
        results = [stored_json(row["result"], "run control result") for row in rows]
        if rows and rows[-1]["id"] < head:
            next_after = rows[-1]["id"]
    payload = {"run_control_history": results}
    if "limit" in arguments:
        payload["page"] = {"through": head, "next_after": next_after}
    return payload


def _check_activation(db, run, operation, arguments):
    if db.schema_version == RUN_CONTROL_VERSION:
        return None
    observations = []
    declared = {(item["run_id"], item["launch_id"]) for item in arguments["isolated_legacy_launches"]}
    for row in db.execute(
        "SELECT id, launch_id, state FROM runs WHERE state NOT IN ('succeeded', 'failed', 'interrupted') ORDER BY id"
    ):
        if row["state"] not in ACTIVE:
            raise invalid(f"Cannot classify launch compatibility for run {row['id']}.")
        if operation == "recover_run" and row["id"] == run["id"]:
            # The target already passed recovery's liveness and isolation checks.
            continue
        run_id, launch_id = row["id"], row["launch_id"]
        observed = lifecycle.writer_observation(db.store_root, run_id, launch_id)
        observations.append({"run_id": run_id, "launch_id": launch_id, "liveness": observed})
        if observed["state"] == "released":
            continue
        if observed["state"] == "locked":
            if observed["record"].get("writer_protocol") == RUN_CONTROL_VERSION:
                continue
            raise Error("incompatible_writer", f"Run {run_id} has a locked matching pre-upgrade liveness record.")
        if (run_id, launch_id) not in declared:
            raise Error(
                "legacy_writer_unconfirmed",
                f"Run {run_id}, launch {launch_id} lacks compatibility evidence for activation. "
                "Inspect its launch and establish isolation before declaring it in isolated_legacy_launches.",
            )
    return {"from": db.schema_version, "to": RUN_CONTROL_VERSION, "other_launches": observations}


def _check_release(before, arguments):
    held = {item["checkpoint_id"] for item in before["checkpoint_protections"]
            if item["operator_request_id"] is not None}
    if set(arguments["checkpoint_ids"]) - held:
        raise invalid("A requested protection is not held by this run's administrative record.")
    continuation = before["continuation"]
    if arguments["release_continuation"] and (continuation is None or continuation["operator_request_id"] is None):
        raise invalid("This run has no administrative continuation reservation to release.")


def _recover(db, run, reconcile, *, capture_output):
    run_id, launch_id = run["id"], run["launch_id"]
    if run["state"] not in ACTIVE:
        raise invalid("Recovery requires an accepted or running run.")
    if capture_output and reconcile(db, run_id) in TERMINAL:
        return {"liveness": {"state": "matched_release"}, "completed_by": "matched_liveness_release",
                "process_exit_confirmed": True, "log_handling": "normal_reconciliation"}
    observed = lifecycle.writer_observation(db.store_root, run_id, launch_id)
    if observed["state"] == "locked":
        raise Error("writer_active", "The matching liveness lock remains held.")
    lifecycle.fence_run(db, run_id, launch_id)
    return {"liveness": observed, "completed_by": "store_terminal_fence",
            "process_exit_confirmed": False, "log_handling": "no_reconciled_capture"}


def _add_protections(db, run_id, operation_id, checkpoint_ids):
    db.executemany(
        """INSERT INTO checkpoint_protections (run_id, checkpoint_id, operation_id) VALUES (?, ?, ?)
           ON CONFLICT (run_id, checkpoint_id) DO NOTHING""",
        ((run_id, checkpoint_id, operation_id) for checkpoint_id in checkpoint_ids),
    )


def apply(database, db, request_id, operation, arguments, *, reconcile, observed_blobs):
    run = require_identity(db, arguments["target"])
    run_id = run["id"]
    before = _snapshot(db, run)
    if _revision(before) != arguments["target"]["revision"]:
        raise Error("target_changed", "The run or its protections changed. Read a new run control target.")

    observed = None
    if operation == "recover_run":
        observed = _recover(db, run, reconcile, capture_output=arguments["capture_output"])
    elif operation == "protect_checkpoints":
        for checkpoint_id in arguments["checkpoint_ids"]:
            require_checkpoint(database, db, checkpoint_id, observed_blobs=observed_blobs)
    else:
        _check_release(before, arguments)

    activation = _check_activation(db, run, operation, arguments)
    enable_run_control(db)
    operation_id = allocate_ids(db, "run_control_operations")
    db.execute(
        "INSERT INTO run_control_operations (id, run_id, request_id, operation) VALUES (?, ?, ?, ?)",
        (operation_id, run_id, request_id, operation),
    )

    if operation == "recover_run":
        if arguments["retain_input_protections"]:
            _add_protections(db, run_id, operation_id,
                             (item["checkpoint_id"] for item in before["checkpoint_protections"]))
        if arguments["retain_continuation"] and before["continuation"] is not None:
            db.execute(
                "INSERT INTO continuation_reservations (run_id, checkpoint_id, operation_id) VALUES (?, ?, ?)",
                (run_id, before["continuation"]["checkpoint_id"], operation_id),
            )
    elif operation == "protect_checkpoints":
        _add_protections(db, run_id, operation_id, arguments["checkpoint_ids"])
    else:
        db.executemany(
            "DELETE FROM checkpoint_protections WHERE run_id=? AND checkpoint_id=?",
            ((run_id, checkpoint_id) for checkpoint_id in arguments["checkpoint_ids"]),
        )
        if arguments["release_continuation"]:
            db.execute("DELETE FROM continuation_reservations WHERE run_id=?", (run_id,))

    return {
        "operation_id": operation_id, "operation": operation, "request_id": request_id,
        "arguments": arguments,
        "caller": {"host": socket.gethostname(), "effective_uid": os.geteuid(), "pid": os.getpid()},
        "applied_at": lifecycle.now(), "result": "applied",
        "activation": activation, "recovery_observation": observed,
        "before": before, "after": _snapshot(db, _run(db, run_id)),
    }
