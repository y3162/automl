"""Evaluation journal, direct provenance and snapshot reads.

Immutable values live in the run's events. These secondary indexes make them
addressable without loading the full history. The global event sequence also
provides an as-of boundary for a cursor, including evaluation state changes.
"""

from __future__ import annotations

import base64
import binascii
import json
from uuid import uuid4

from automl.transform import validate_stages

from .errors import ExperimentError


EVALUATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    run_id TEXT NOT NULL REFERENCES runs(id),
    evaluation_id TEXT NOT NULL,
    request_id TEXT,
    started INTEGER NOT NULL UNIQUE REFERENCES events(id),
    finished INTEGER REFERENCES events(id),
    PRIMARY KEY (run_id, evaluation_id),
    UNIQUE (run_id, request_id)
);
CREATE INDEX IF NOT EXISTS eval_by_run ON evaluations(run_id, started);
CREATE INDEX IF NOT EXISTS eval_logs_by_run ON events(run_id, id) WHERE kind='evaluation_log';
CREATE TABLE IF NOT EXISTS evaluation_sources (
    source_run TEXT NOT NULL,
    source_eval TEXT NOT NULL,
    derived_event INTEGER NOT NULL REFERENCES evaluations(started),
    relation TEXT NOT NULL,
    PRIMARY KEY (source_run, source_eval, derived_event),
    FOREIGN KEY (source_run, source_eval) REFERENCES evaluations(run_id, evaluation_id)
);
CREATE TABLE IF NOT EXISTS evaluation_objects (
    event_id INTEGER PRIMARY KEY REFERENCES events(id),
    run_id TEXT NOT NULL,
    evaluation_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    object_id TEXT NOT NULL,
    UNIQUE (run_id, evaluation_id, kind, object_id),
    FOREIGN KEY (run_id, evaluation_id) REFERENCES evaluations(run_id, evaluation_id)
);
CREATE INDEX IF NOT EXISTS eval_object_sequence
    ON evaluation_objects(run_id, evaluation_id, kind, event_id);
CREATE TABLE IF NOT EXISTS aggregate_inputs (
    aggregate_event INTEGER NOT NULL REFERENCES evaluation_objects(event_id),
    position INTEGER NOT NULL,
    input_event INTEGER NOT NULL REFERENCES evaluation_objects(event_id),
    reference TEXT NOT NULL,
    PRIMARY KEY (aggregate_event, position)
);
CREATE INDEX IF NOT EXISTS eval_used_by ON aggregate_inputs(input_event, aggregate_event);
CREATE TABLE IF NOT EXISTS decision_inputs (
    decision_event INTEGER PRIMARY KEY REFERENCES events(id),
    aggregate_event INTEGER NOT NULL REFERENCES evaluation_objects(event_id)
);
CREATE INDEX IF NOT EXISTS eval_decisions_by_input ON decision_inputs(aggregate_event);
"""

_MAX_EVENT = 2**63 - 1
_MAX_PAGE = 1000
_END_STATES = ("succeeded", "failed", "interrupted")


def _invalid(message, **details):
    return ExperimentError("invalid_request", message, **details)


def _missing(kind, **details):
    return ExperimentError("not_found", f"Unknown {kind}", kind=kind, **details)


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise _invalid("Expected finite, JSON-serializable evaluation data", reason=str(exc)) from exc


def _identifier(value, name):
    if not isinstance(value, str) or not value:
        raise _invalid(f"{name} must be a non-empty string", field=name)
    return value


def _compare(saved, proposed, **ids):
    """Compare the serialized form so retries preserve types as well as values."""
    if _json(saved) != _json(proposed):
        keys = set(saved) | set(proposed)
        fields = sorted(k for k in keys if k not in saved or k not in proposed
                        or _json(saved[k]) != _json(proposed[k]))
        raise _invalid("Conflicting evaluation record", fields=fields, **ids)


def _evaluation(db, run, evaluation):
    row = db.execute(
        "SELECT started, finished FROM evaluations WHERE run_id=? AND evaluation_id=?",
        (run, evaluation),
    ).fetchone()
    if row is None:
        raise _missing("evaluation", run_id=run, evaluation_id=evaluation)
    return row


def _open(row, run, evaluation):
    if row["finished"] is not None:
        raise _invalid("Evaluation is already closed", run_id=run, evaluation_id=evaluation)


def _payload(db, event_id):
    return json.loads(db.execute("SELECT payload FROM events WHERE id=?", (event_id,)).fetchone()[0])


def _object(db, run, evaluation, kind, identifier, *, required=True):
    row = db.execute(
        "SELECT event_id FROM evaluation_objects "
        "WHERE run_id=? AND evaluation_id=? AND kind=? AND object_id=?",
        (run, evaluation, kind, identifier),
    ).fetchone()
    if row is None and required:
        raise _missing(kind, run_id=run, evaluation_id=evaluation, **{f"{kind}_id": identifier})
    return row[0] if row else None


def _decision_links(store, db, data, *, before=_MAX_EVENT):
    def reference(run, evaluation, aggregate):
        store.run(db, _identifier(run, "run_id"))
        if evaluation is not None:
            _evaluation(db, run, _identifier(evaluation, "evaluation_id"))
        if aggregate is not None:
            _identifier(evaluation, "evaluation_id")
            return _object(db, run, evaluation, "aggregate", _identifier(aggregate, "aggregate_id"))
        return None

    source = reference(data["run_id"], data.get("evaluation_id"), data.get("aggregate_id"))
    if data.get("followup_run") is not None:
        store.run(db, _identifier(data["followup_run"], "followup_run"))
    evidence = data.get("evidence", [])
    if not isinstance(evidence, list):
        raise _invalid("Evidence must be an ordered list", field="evidence")
    for item in evidence:
        if not isinstance(item, dict) or set(item) - {"role", "run_id", "evaluation_id", "aggregate_id"}:
            raise _invalid("Invalid evidence reference", field="evidence")
        _identifier(item.get("role"), "role")
        reference(item.get("run_id"), item.get("evaluation_id"), item.get("aggregate_id"))
    if data.get("corrects") is not None:
        corrected = _identifier(data["corrects"], "corrects")
        row = db.execute("SELECT id FROM events WHERE kind='decision_recorded' AND id<? AND "
                         "json_extract(CASE WHEN json_valid(payload) THEN payload END,'$.decision_id')=?",
                         (before, corrected)).fetchone()
        if row is None:
            raise _missing("decision", decision_id=corrected)
    return source


def verify_decision(store, db, run, event, data):
    if data.get("run_id") != run:
        raise ValueError("Decision history disagrees with its owner")
    _identifier(data.get("decision_id"), "decision_id")
    source = _decision_links(store, db, data, before=event)
    index = db.execute("SELECT aggregate_event FROM decision_inputs WHERE decision_event=?", (event,)).fetchone()
    if source != (index[0] if index else None):
        raise ValueError("Decision aggregate disagrees with its reverse index")
    if "request_id" in data:
        args = {key: value for key, value in data.items() if key not in {"request_id", "decision_id"}}
        if store.request(db, data["request_id"], "record_decision", args) != data["decision_id"]:
            raise ValueError("Decision disagrees with its request receipt")


def _page(db, scope, limit, cursor, sql, params, key, unpack, *, initial_position=0):
    if type(limit) is not int or not 1 <= limit <= _MAX_PAGE:
        raise _invalid("limit must be a positive integer within the page limit", max_limit=_MAX_PAGE)
    if cursor is None:
        until = db.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]
        position = initial_position
    else:
        try:
            version, saved_scope, until, position = json.loads(
                base64.b64decode(cursor, altchars=b"-_", validate=True)
            )
            if (version != 1 or saved_scope != scope or type(until) is not int
                    or type(position) is not int or not 0 <= until <= _MAX_EVENT
                    or not 0 <= position <= _MAX_EVENT):
                raise ValueError
        except (ValueError, TypeError, binascii.Error) as exc:
            raise _invalid("Invalid cursor or cursor belongs to a different query") from exc
    rows = db.execute(sql, {**params, "until": until, "pos": position, "limit": limit + 1}).fetchall()
    next_cursor = None
    if len(rows) > limit:
        rows.pop()
        token = _json([1, scope, until, rows[-1]["pos"]]).encode()
        next_cursor = base64.urlsafe_b64encode(token).decode()
    return {key: [unpack(row) for row in rows], "next_cursor": next_cursor}, until


# Only these evaluation logs describe data provenance. Other messages are
# diagnostics, including when appended after the evaluation ended.
_DATA_MESSAGES = ("dataset_opened", "dataset_split", "evaluation_targets")
_DATA_LOG_SQL = ", ".join(f"'{message}'" for message in _DATA_MESSAGES)

_EVAL_SELECT = f"""
    SELECT v.started AS pos, min(coalesce(v.finished, :until), :until) AS boundary,
        s.payload AS started, f.payload AS finished, m.payload AS measured_model,
        measure.payload AS measurement, prepared.payload AS prepared,
        (SELECT json_group_array(json(payload)) FROM (
            SELECT l.payload FROM events l WHERE l.run_id=v.run_id AND l.kind='evaluation_log'
              AND l.id BETWEEN v.started AND min(coalesce(v.finished, :until), :until)
              AND json_extract(l.payload, '$.evaluation_id')=v.evaluation_id
              AND json_extract(l.payload, '$.message') IN ({_DATA_LOG_SQL}) ORDER BY l.id
        )) AS dataset_events
    FROM evaluations v
    JOIN events s ON s.id=v.started
    LEFT JOIN events f ON f.id=v.finished AND f.id<=:until
    LEFT JOIN evaluation_objects o ON o.run_id=v.run_id AND o.evaluation_id=v.evaluation_id
         AND o.kind='target' AND o.object_id='model'
    LEFT JOIN events m ON m.id=o.event_id AND m.id<=min(coalesce(v.finished, :until), :until)
    LEFT JOIN evaluation_objects mark ON mark.run_id=v.run_id AND mark.evaluation_id=v.evaluation_id
         AND mark.kind='measurement' AND mark.object_id='start'
    LEFT JOIN events measure ON measure.id=mark.event_id AND measure.id<=min(coalesce(v.finished, :until), :until)
    LEFT JOIN evaluation_objects p ON p.run_id=v.run_id AND p.evaluation_id=v.evaluation_id
         AND p.kind='preparation' AND p.object_id='input'
    LEFT JOIN events prepared ON prepared.id=p.event_id
         AND prepared.id<=min(coalesce(v.finished, :until), :until)
"""


def _describe(row):
    start = json.loads(row["started"])
    end = json.loads(row["finished"]) if row["finished"] is not None else {}
    if row["prepared"] is not None:
        start["target"].update(json.loads(row["prepared"])["target"])
    if row["measured_model"] is not None:
        model = json.loads(row["measured_model"])
        start["target"]["model_sha256"] = model["model_sha256"]
        if "model_fingerprints" in model:
            start["target"]["model_fingerprints"] = model["model_fingerprints"]
    conditions = start["conditions"]
    versions = conditions.get("versions") if isinstance(conditions, dict) else None
    fixed_versions = versions.copy() if isinstance(versions, dict) else {}
    dataset_events = json.loads(row["dataset_events"])
    opened = {e["component"]: e["version"] for e in dataset_events if e["message"] == "dataset_opened"}
    if isinstance(versions, dict):
        versions.update(opened)
    return {
        **end, "run_id": start["run_id"], "evaluation_id": start["evaluation_id"],
        "target": start["target"], "conditions": conditions, "planned": start["planned"],
        "measurement": json.loads(row["measurement"]) if row["measurement"] else None,
        "fixed_versions": fixed_versions, "opened_versions": opened, "dataset_events": dataset_events,
        "relation": start["relation"], "source_evaluations": start["source_evaluations"],
        "state": end.get("state", "running"), "complete": end.get("complete"), "reason": end.get("reason"),
    }


def _measured_targets(db, run, evaluation, until):
    rows = db.execute("SELECT o.object_id, e.payload -> '$.target', e.payload -> '$.transform_stages' "
                      "FROM evaluation_objects o "
                      "JOIN events e ON e.id=o.event_id WHERE o.run_id=? AND o.evaluation_id=? "
                      "AND o.kind='result' AND o.event_id<=? ORDER BY o.event_id", (run, evaluation, until))
    targets = []
    for key, target, stages in rows:
        item = {"result_id": key, "target": json.loads(target)}
        if stages is not None:
            item["transform_stages"] = json.loads(stages)
        targets.append(item)
    return targets


def _input_references(db, run, evaluation, until):
    rows = db.execute("SELECT o.object_id, i.reference FROM evaluation_objects o "
                      "LEFT JOIN aggregate_inputs i ON i.aggregate_event=o.event_id "
                      "WHERE o.run_id=? AND o.evaluation_id=? AND o.kind='aggregate' AND o.event_id<=? "
                      "ORDER BY o.event_id, i.position", (run, evaluation, until))
    aggregates = {}
    for aggregate, reference in rows:
        inputs = aggregates.setdefault(aggregate, [])
        if reference is not None:
            inputs.append(json.loads(reference))
    return aggregates


def prediction_lineage(db, artifact, *, consumer_run):
    """Read the producer at output publication (or at admission for an input copy)."""
    producer = artifact["run_id"]
    eid = artifact["details"].get("evaluation_id")
    origin = {"run_id": producer, "artifact_id": artifact["id"], "evaluation_id": eid,
              "files": {name: {"size": entry["size"], "sha256": entry["sha256"]}
                        for name, entry in artifact["files"].items()}}
    if artifact["kind"] == "input_predictions":
        # An input copy can itself be selected. Keep its original artifact/path.
        origin["input"] = artifact["details"]
    if artifact["kind"] == "input_predictions" and eid is None:
        # Admission publishes its own input copy atomically with the new run.
        publication = db.execute(
            "SELECT e.id FROM events e JOIN runs r ON r.id=e.run_id WHERE r.id=? AND e.kind='run_accepted' "
            "AND json_extract(r.record, '$.input_predictions_artifact')=?", (producer, artifact["id"]),
        ).fetchone()
    else:
        publication = db.execute(
            "SELECT id FROM events WHERE run_id=? AND kind IN ('artifact_saved','start_state_saved') "
            "AND json_extract(payload,'$.artifact_id')=? ORDER BY id LIMIT 1", (producer, artifact["id"]),
        ).fetchone()
    if publication is None:
        raise _invalid("Prediction artifact has no recorded publication boundary",
                       artifact_id=artifact["id"], consumer_run=consumer_run)
    until = publication[0]
    if eid is None:
        rows = db.execute("SELECT * FROM events WHERE run_id=? AND kind IN ('dataset_opened','dataset_split') "
                          "AND id<=? ORDER BY id", (producer, until))
    else:
        params = {"run": producer, "eid": eid, "until": until}
        row = db.execute(_EVAL_SELECT + " WHERE v.run_id=:run AND v.evaluation_id=:eid AND v.started<=:until",
                         params).fetchone()
        if row is None:
            raise _invalid("Prediction artifact has no producing evaluation at publication", **origin)
        origin["evaluation"] = _describe(row)
        origin["evaluation"]["measured_targets"] = _measured_targets(db, producer, eid, row["boundary"])
        origin["evaluation"]["aggregate_inputs"] = _input_references(db, producer, eid, row["boundary"])
        rows = db.execute(f"""SELECT * FROM events WHERE run_id=:run AND id BETWEEN :start AND min(:until,
                coalesce((SELECT finished FROM evaluations WHERE run_id=:run AND evaluation_id=:eid), :until))
                AND json_extract(payload,'$.evaluation_id')=:eid AND (kind='evaluation_started' OR
                (kind='evaluation_log' AND json_extract(payload,'$.message') IN ({_DATA_LOG_SQL})))
                ORDER BY id""", {**params, "start": row["pos"]})
    origin["events"] = [{**record, "payload": json.loads(record["payload"])} for record in rows]
    return origin


def _prediction_input(db, data):
    target = data["target"]
    if not isinstance(target, dict):
        return
    if "prediction_origin" in target:
        data["prediction_origin"] = target["prediction_origin"]
        return
    identifier = target.get("prediction_artifact") or target.get("input_predictions_artifact")
    if not identifier:
        return
    artifact = db.execute("SELECT id,run_id,kind,details,files FROM artifacts WHERE id=?",
                          (identifier,)).fetchone()
    if artifact is None:
        raise _missing("prediction artifact", artifact_id=identifier)
    origin = {**artifact, "details": json.loads(artifact["details"]), "files": json.loads(artifact["files"])}
    data["prediction_origin"] = prediction_lineage(db, origin, consumer_run=data["run_id"])


def tracking_evaluations(db, run_id):
    """Project the same bounded evaluation records used by the public history API."""
    rows = db.execute(_EVAL_SELECT + " WHERE v.run_id=:run ORDER BY v.started",
                      {"run": run_id, "until": _MAX_EVENT})
    result = {}
    for row in rows:
        data = _describe(row)
        eid = data["evaluation_id"]
        _prediction_input(db, data)
        data["measured_targets"] = _measured_targets(db, run_id, eid, row["boundary"])
        data["aggregate_inputs"] = _input_references(db, run_id, eid, row["boundary"])
        result[eid] = data
    return result


def _requested_input_kind(target):
    if not isinstance(target, dict):
        raise ValueError("Planned evaluation has no structured input target")
    if target.get("checkpoint_id") or target.get("models"):
        return "model"
    if any(target.get(key) for key in ("input_predictions_artifact", "predictions_sha256", "prediction_artifact")):
        return "predictions"
    return "measurements"


def evaluation_target(db, run, evaluation):
    row = _evaluation(db, run, evaluation)
    target = _payload(db, row["started"])["target"]
    prepared = _object(db, run, evaluation, "preparation", "input", required=False)
    return target if prepared is None else {**target, **_payload(db, prepared)["target"]}


def _input_publication(db, run, evaluation, reserved, measured, kind, artifact):
    return db.execute(
        "SELECT COUNT(*) FROM events e JOIN artifacts a ON "
        "a.id=CASE WHEN json_valid(e.payload) THEN json_extract(e.payload,'$.artifact_id') END "
        "WHERE e.run_id=? AND e.id BETWEEN ? AND ? AND e.kind='start_state_saved' AND json_valid(e.payload) "
        "AND json_extract(e.payload,'$.evaluation_id')=? AND a.run_id=e.run_id AND a.id=? AND a.kind=?",
        (run, reserved, measured, evaluation, artifact, "start_state" if kind == "model" else "input_predictions"),
    ).fetchone()[0] == 1


def evaluation_input_issues(db, run):
    """Check input publication and measurement boundaries for accepted runtime evaluations."""
    rows = db.execute("""
        SELECT v.evaluation_id, v.started, v.finished, s.payload AS request, f.payload AS outcome,
               p.event_id AS preparation, prep.payload AS prepared,
               m.event_id AS measurement, meas.payload AS measured
        FROM evaluations v JOIN events s ON s.id=v.started AND s.run_id=v.run_id
        LEFT JOIN events f ON f.id=v.finished AND f.run_id=v.run_id AND f.kind='evaluation_finished'
        LEFT JOIN evaluation_objects p ON p.run_id=v.run_id AND p.evaluation_id=v.evaluation_id
             AND p.kind='preparation' AND p.object_id='input'
        LEFT JOIN events prep ON prep.id=p.event_id AND prep.run_id=v.run_id AND prep.kind='evaluation_input_prepared'
        LEFT JOIN evaluation_objects m ON m.run_id=v.run_id AND m.evaluation_id=v.evaluation_id
             AND m.kind='measurement' AND m.object_id='start'
        LEFT JOIN events meas ON meas.id=m.event_id AND meas.run_id=v.run_id
             AND meas.kind='evaluation_measurement_started'
        WHERE v.run_id=? AND CASE WHEN json_valid(s.payload) THEN json_extract(s.payload,'$.prepare_input') END=1
        ORDER BY v.started
    """, (run,))
    issues = []
    for row in rows:
        eid = row["evaluation_id"]
        artifact = None
        try:
            request = json.loads(row["request"])
            outcome = json.loads(row["outcome"]) if row["finished"] is not None else {}
            if request["evaluation_id"] != eid or request["run_id"] != run:
                raise ValueError("Evaluation receipt references a different evaluation")
            if outcome and (outcome["evaluation_id"] != eid or outcome["run_id"] != run):
                raise ValueError("Evaluation outcome references a different evaluation")
            target = request["target"]
            kind = _requested_input_kind(target)
            if row["preparation"] is not None:
                prepared = json.loads(row["prepared"])
                resolved = prepared["target"]
                if (prepared["evaluation_id"] != eid or not isinstance(resolved, dict)
                        or set(resolved) - {"model_definitions", "model_source_id", "source_run", "progress", "metric"}):
                    raise ValueError("Input preparation references a different evaluation or has an invalid resolved target")
                for field in resolved.keys() & target.keys():
                    if target[field] is not None and _json(target[field]) != _json(resolved[field]):
                        raise ValueError(f"Input preparation changed the declared {field}")
                if row["preparation"] <= row["started"] or (row["finished"] is not None and
                                                               row["preparation"] >= row["finished"]):
                    raise ValueError("Evaluation input preparation is out of order")
            if row["measurement"] is None:
                if (outcome.get("state") == "succeeded" or outcome.get("failure_phase") == "measurement"
                        or db.execute("SELECT 1 FROM evaluation_objects WHERE run_id=? AND evaluation_id=? "
                                      "AND kind IN ('result','aggregate') LIMIT 1", (run, eid)).fetchone()):
                    raise ValueError("Evaluation has results or a reported measurement without a measurement start")
                continue
            if (row["preparation"] is None or row["preparation"] >= row["measurement"]
                    or row["finished"] is not None and row["measurement"] >= row["finished"]):
                raise ValueError("Evaluation input preparation or measurement is out of order")
            measurement = json.loads(row["measured"])
            artifact = measurement["input_artifact"]
            if measurement["evaluation_id"] != eid or measurement["input_kind"] != kind:
                raise ValueError("Measurement differs from its reserved target")
            if kind == "measurements":
                if artifact is not None:
                    raise ValueError("Saved-measurement evaluation unexpectedly specifies an input artifact")
                continue
            if not _input_publication(db, run, eid, row["preparation"], row["measurement"], kind, artifact):
                raise ValueError(f"Evaluation measurement has no retained {kind} input publication")
        except (ExperimentError, KeyError, TypeError, ValueError) as exc:
            issues.append({"run_id": run, "evaluation_id": eid, "item": "evaluation_input",
                           "artifact_id": artifact, "reason": str(exc)})
    return issues


def planned_stage_problem(db, run, *, require_success=True):
    """Match each planned measurement to the request, with its own input and completion boundary."""
    rows = db.execute("""
        SELECT v.evaluation_id, s.payload AS request, s.id AS reserved, m.id AS measured,
               m.payload AS measurement, f.id AS finished, f.payload AS report
        FROM evaluations v JOIN events s ON s.id=v.started AND s.run_id=v.run_id
        LEFT JOIN evaluation_objects o ON o.run_id=v.run_id AND o.evaluation_id=v.evaluation_id
             AND o.kind='measurement' AND o.object_id='start'
        LEFT JOIN events m ON m.id=o.event_id AND m.run_id=v.run_id AND m.kind='evaluation_measurement_started'
        LEFT JOIN events f ON f.id=v.finished AND f.run_id=v.run_id AND f.kind='evaluation_finished'
        WHERE v.run_id=? AND CASE WHEN json_valid(s.payload) THEN json_extract(s.payload,'$.planned') END=1
    """, (run,)).fetchall()
    if require_success and not rows:
        return "Evaluation stage has no planned evaluation"
    for row in rows:
        eid = row["evaluation_id"]
        request = json.loads(row["request"])
        report = json.loads(row["report"]) if row["report"] is not None else {}
        if (request["evaluation_id"] != eid or request["run_id"] != run or
                report and (report["evaluation_id"] != eid or report["run_id"] != run)):
            return f"Planned evaluation {eid} references a different evaluation"
        if require_success or report.get("state") == "succeeded":
            if not row["measured"] or not row["finished"] or not row["reserved"] < row["measured"] < row["finished"]:
                return f"Planned evaluation {eid} has no completed measurement"
            if report["state"] != "succeeded" or report["complete"] is not True:
                return f"Planned evaluation {eid} did not complete successfully"
            if any(_object(db, run, eid, "aggregate", a, required=False) is None for a in report["aggregate_ids"]):
                return f"Planned evaluation {eid} is missing a required aggregate"
        if not row["measured"]:
            continue
        kind = _requested_input_kind(request["target"])
        measurement = json.loads(row["measurement"])
        artifact = measurement.get("input_artifact")
        if measurement.get("evaluation_id") != eid or measurement.get("input_kind") != kind:
            return f"Planned evaluation {eid} measurement differs from its reserved target"
        if kind == "measurements":
            if artifact is not None:
                return f"Saved-measurement evaluation {eid} unexpectedly specifies an input artifact"
            continue
        if not _input_publication(db, run, eid, row["reserved"], row["measured"], kind, artifact):
            return f"Planned evaluation {eid} has no prepared {kind} input"
    return None


def _event_data(row):
    return json.loads(row["data"])


def _source_refs(sources, relation, reason):
    if relation is not None:
        _identifier(relation, "relation")
    refs = []
    seen = set()
    for source in sources:
        if isinstance(source, dict):
            run, evaluation = source.get("run_id"), source.get("evaluation_id")
        elif isinstance(source, (tuple, list)) and len(source) == 2:
            run, evaluation = source
        else:
            raise _invalid("Expected a source run and evaluation")
        ref = {"run_id": _identifier(run, "run_id"),
               "evaluation_id": _identifier(evaluation, "evaluation_id"), "relation": relation}
        if reason is not None:
            ref["reason"] = reason
        key = (ref["run_id"], ref["evaluation_id"])
        if key in seen:
            raise _invalid("Duplicate source evaluation", **ref)
        seen.add(key)
        refs.append(ref)
    if bool(refs) != bool(relation):
        raise _invalid("A derived evaluation needs both a relation and source evaluations")
    if relation == "correction" and not reason:
        raise _invalid("A correction needs a reason", relation=relation)
    return refs


class EvaluationHistory:
    """Read and write evaluation records in a project's Store."""

    def __init__(self, store):
        self.store = store

    def begin_evaluation(self, run_id, target, conditions, *, request_id=None, planned=False,
                         relation=None, source_evaluations=(), reason=None, on_create=None,
                         prepare_input=False):
        """Reserve an evaluation and acquire any input lease in the same transaction.

        Only the creator prepares the inputs and runs the measurement. A retry
        can refer to the original evaluation even after its lease is released.
        """
        if request_id is not None:
            _identifier(request_id, "request_id")
        if type(planned) is not bool:
            raise _invalid("planned must be a boolean", field="planned")
        if type(prepare_input) is not bool:
            raise _invalid("prepare_input must be a boolean", field="prepare_input")
        if planned and not isinstance(target, dict):
            raise _invalid("A planned evaluation needs a structured input target")
        sources = _source_refs(source_evaluations, relation, reason)
        request = {
            "run_id": run_id, "target": target, "conditions": conditions,
            "relation": relation, "source_evaluations": sources, "reason": reason,
            "request_id": request_id, "planned": planned,
        }
        if prepare_input:
            request["prepare_input"] = True
        _json(request)
        with self.store.transaction(write=True) as db:
            run = self.store.run(db, run_id)
            if request_id is not None:
                row = db.execute("SELECT evaluation_id, started FROM evaluations "
                                 "WHERE run_id=? AND request_id=?", (run_id, request_id)).fetchone()
                if row:
                    original = _payload(db, row["started"])
                    original.pop("evaluation_id")
                    comparable = request
                    if prepare_input and "prepare_input" not in original:
                        # Older input receipts recorded the declared arguments together
                        # with resolved facts. Compare their exact recorded contract.
                        comparable = {k: v for k, v in request.items() if k != "prepare_input"}
                    _compare(original, comparable, request_id=request_id, run_id=run_id)
                    return row["evaluation_id"], False
            if run["status"] not in ("accepted", "running"):
                raise _invalid("A new evaluation needs an active run", run_id=run_id,
                               status=run["status"])
            if planned and run["stages"].get("evaluate") not in ("pending", "running"):
                raise _invalid("Planned evaluation needs an active evaluate stage", run_id=run_id)
            for source in sources:
                _evaluation(db, source["run_id"], source["evaluation_id"])
            eid = str(uuid4())
            event_id = self.store.event(db, run_id, "evaluation_started",
                                        {**request, "evaluation_id": eid})
            db.execute("INSERT INTO evaluations(run_id,evaluation_id,request_id,started) "
                       "VALUES(?,?,?,?)", (run_id, eid, request_id, event_id))
            db.executemany("INSERT INTO evaluation_sources VALUES(?,?,?,?)",
                           [(s["run_id"], s["evaluation_id"], event_id, relation) for s in sources])
            if on_create is not None:
                on_create(db, eid)
            return eid, True

    @staticmethod
    def require_open(db, run, evaluation):
        _open(_evaluation(db, run, evaluation), run, evaluation)

    def log_evaluation(self, run_id, evaluation_id, message, *, request_id=None, **details):
        with self.store.transaction(write=True) as db:
            return self.log_in_transaction(db, run_id, evaluation_id, message, details, request_id=request_id)

    def log_in_transaction(self, db, run_id, evaluation_id, message, details, *, request_id=None):
        data = {**details, "run_id": run_id, "evaluation_id": evaluation_id, "message": message}
        _json(data)
        row = _evaluation(db, run_id, evaluation_id)
        scope = f"evaluation-log:{run_id}:{evaluation_id}"
        existing = self.store.request(db, request_id, "log_evaluation", data, scope=scope)
        if existing is not None:
            return existing
        if message in _DATA_MESSAGES:
            _open(row, run_id, evaluation_id)
        if message == "dataset_opened":
            _identifier(data.get("component"), "component")
            _identifier(data.get("version"), "version")
        event = self.store.event(db, run_id, "evaluation_log", data)
        self.store.receipt(db, request_id, "log_evaluation", data, event, scope=scope)
        return event

    def start_measurement(self, db, run, evaluation, kind, artifact):
        row = _evaluation(db, run, evaluation)
        _open(row, run, evaluation)
        if (_payload(db, row["started"]).get("prepare_input") and
                _object(db, run, evaluation, "preparation", "input", required=False) is None):
            raise _invalid("Evaluation input has not been prepared", run_id=run, evaluation_id=evaluation)
        event = self.store.event(db, run, "evaluation_measurement_started", {
            "evaluation_id": evaluation, "input_kind": kind, "input_artifact": artifact,
        })
        db.execute("INSERT INTO evaluation_objects VALUES(?,?,?,?,?)",
                   (event, run, evaluation, "measurement", "start"))

    def prepare_input(self, run, evaluation, target):
        """Record resolved facts separately from the immutable request arguments."""
        with self.store.transaction(write=True) as db:
            self.require_open(db, run, evaluation)
            event = self.store.event(db, run, "evaluation_input_prepared", {
                "evaluation_id": evaluation, "target": target,
            })
            db.execute("INSERT INTO evaluation_objects VALUES(?,?,?,?,?)",
                       (event, run, evaluation, "preparation", "input"))

    def identify_model(self, run_id, evaluation_id, digest, *, fingerprints=None):
        """Record the frozen model after registration and before the first measurement."""
        data = {"run_id": run_id, "evaluation_id": evaluation_id, "model_sha256": digest}
        if fingerprints is not None:
            data["model_fingerprints"] = fingerprints
        with self.store.transaction(write=True) as db:
            row = _evaluation(db, run_id, evaluation_id)
            previous = _object(db, run_id, evaluation_id, "target", "model", required=False)
            if previous:
                saved = _payload(db, previous)
                field = "model_fingerprints" if "model_fingerprints" in saved else "model_sha256"
                _compare({field: saved[field]}, {field: data.get(field)}, evaluation_id=evaluation_id)
                return
            _open(row, run_id, evaluation_id)
            event = self.store.event(db, run_id, "evaluation_model_frozen", data)
            db.execute("INSERT INTO evaluation_objects VALUES(?,?,?,?,?)",
                       (event, run_id, evaluation_id, "target", "model"))

    def record_result(self, run_id, evaluation_id, result_id, target, value, *, transform_stages=None):
        _identifier(result_id, "result_id")
        data = {"run_id": run_id, "evaluation_id": evaluation_id,
                "result_id": result_id, "target": target, "value": value}
        if transform_stages is not None:
            try:
                validate_stages(transform_stages)
            except ValueError as exc:
                raise _invalid(str(exc), field="transform_stages", evaluation_id=evaluation_id,
                               result_id=result_id) from exc
            if transform_stages:
                data["transform_stages"] = list(transform_stages)
        _json(data)
        with self.store.transaction(write=True) as db:
            row = _evaluation(db, run_id, evaluation_id)
            previous = _object(db, run_id, evaluation_id, "result", result_id, required=False)
            if previous is not None:
                saved = _payload(db, previous)
                _compare(saved, data, evaluation_id=evaluation_id, result_id=result_id)
                return saved
            _open(row, run_id, evaluation_id)
            event_id = self.store.event(db, run_id, "evaluation_result", data)
            db.execute("INSERT INTO evaluation_objects VALUES(?,?,?,?,?)",
                       (event_id, run_id, evaluation_id, "result", result_id))
            return data

    def publish_aggregate(self, run_id, evaluation_id, aggregate_id, value, conditions,
                          provisional, inputs):
        _identifier(aggregate_id, "aggregate_id")
        if type(provisional) is not bool:
            raise _invalid("provisional must be a boolean", field="provisional")
        data = {"run_id": run_id, "evaluation_id": evaluation_id, "aggregate_id": aggregate_id,
                "value": value, "conditions": conditions, "provisional": provisional}
        _json(data)
        references = list(inputs)
        with self.store.transaction(write=True) as db:
            row = _evaluation(db, run_id, evaluation_id)
            existing = _object(db, run_id, evaluation_id, "aggregate", aggregate_id, required=False)
            if existing is not None:
                saved = _payload(db, existing)
                old_inputs = [json.loads(r[0]) for r in db.execute(
                    "SELECT reference FROM aggregate_inputs WHERE aggregate_event=? ORDER BY position",
                    (existing,),
                )]
                _compare({**saved, "inputs": old_inputs}, {**data, "inputs": references},
                         evaluation_id=evaluation_id, aggregate_id=aggregate_id)
                return saved
            _open(row, run_id, evaluation_id)
            rows = []
            for index, ref in enumerate(references, 1):
                if not isinstance(ref, dict) or ref.get("kind") not in ("result", "aggregate"):
                    raise _invalid("Expected a result or aggregate input reference", position=index)
                kind = ref["kind"]
                key = f"{kind}_id"
                source = _object(db, _identifier(ref.get("run_id"), "run_id"),
                                 _identifier(ref.get("evaluation_id"), "evaluation_id"),
                                 kind, _identifier(ref.get(key), key))
                rows.append((index, source, _json(ref)))
            event_id = self.store.event(db, run_id, "aggregate_published", data)
            db.execute("INSERT INTO evaluation_objects VALUES(?,?,?,?,?)",
                       (event_id, run_id, evaluation_id, "aggregate", aggregate_id))
            db.executemany("INSERT INTO aggregate_inputs VALUES(?,?,?,?)",
                           [(event_id, *item) for item in rows])
            return data

    def finish_evaluation(self, run_id, evaluation_id, state, *, complete=None,
                          reason=None, aggregate_ids=(), **details):
        if state not in _END_STATES:
            raise _invalid("Expected a terminal evaluation state", state=state)
        if complete is not None and type(complete) is not bool:
            raise _invalid("complete must be a boolean or null", field="complete")
        if state == "succeeded" and complete is not True:
            raise _invalid("Successful evaluations require a positive completion report")
        aggregates = [_identifier(a, "aggregate_id") for a in aggregate_ids]
        data = {**details, "run_id": run_id, "evaluation_id": evaluation_id,
                "state": state, "complete": complete, "reason": reason, "aggregate_ids": aggregates}
        _json(data)
        with self.store.transaction(write=True) as db:
            row = _evaluation(db, run_id, evaluation_id)
            if row["finished"] is not None:
                saved = _payload(db, row["finished"])
                _compare(saved, data, evaluation_id=evaluation_id)
                return saved
            if state == "succeeded":
                request = _payload(db, row["started"])
                if ((request["planned"] or request.get("prepare_input"))
                        and _object(db, run_id, evaluation_id, "measurement", "start", required=False) is None):
                    raise _invalid("Evaluation has not started measuring", evaluation_id=evaluation_id)
            missing = [a for a in aggregates
                       if _object(db, run_id, evaluation_id, "aggregate", a, required=False) is None]
            if missing:
                raise _invalid("Required aggregates have not been published",
                               evaluation_id=evaluation_id, missing_aggregate_ids=missing)
            _close(self.store, db, run_id, evaluation_id, data)
            return data

    def record_decision(self, run, evaluation, decision, *, aggregate_id=None,
                        followup_run=None, evidence=None, corrects=None, request_id=None):
        data = {"run_id": run, "evaluation_id": evaluation, "decision": decision,
                "aggregate_id": aggregate_id, "followup_run": followup_run}
        if evidence is not None:
            if not isinstance(evidence, (tuple, list)):
                raise _invalid("Evidence must be an ordered list", field="evidence")
            if evidence:
                data["evidence"] = list(evidence)
        if corrects is not None:
            data["corrects"] = corrects
        _json(data)
        with self.store.transaction(write=True) as db:
            previous = self.store.request(db, request_id, "record_decision", data)
            if previous is not None:
                return previous
            source = _decision_links(self.store, db, data)
            decision_id = str(uuid4())
            event = {**data, "decision_id": decision_id}
            if request_id is not None:
                event["request_id"] = request_id
            event_id = self.store.event(db, run, "decision_recorded", event)
            if source is not None:
                db.execute("INSERT INTO decision_inputs VALUES(?,?)", (event_id, source))
            self.store.receipt(db, request_id, "record_decision", data, decision_id)
            return decision_id

    def list_decisions(self, run_id, evaluation_id=None, *, aggregate_id=None, limit, cursor=None):
        """List decisions that cite this run, evaluation, or aggregate as evidence."""
        with self.store.transaction() as db:
            self.store.run(db, run_id)
            if evaluation_id is not None:
                _evaluation(db, run_id, evaluation_id)
            if aggregate_id is not None:
                _identifier(evaluation_id, "evaluation_id")
                _object(db, run_id, evaluation_id, "aggregate", aggregate_id)
            sql = """
                SELECT e.id AS pos, e.payload AS data FROM events e
                WHERE e.kind='decision_recorded' AND e.id>:pos AND e.id<=:until
                AND (
                    (e.run_id=:run AND (:eval IS NULL OR json_extract(e.payload,'$.evaluation_id')=:eval)
                        AND (:aggregate IS NULL OR json_extract(e.payload,'$.aggregate_id')=:aggregate))
                    OR EXISTS (
                        SELECT 1 FROM json_each(e.payload,'$.evidence') ref
                        WHERE json_extract(ref.value,'$.run_id')=:run
                            AND (:eval IS NULL OR json_extract(ref.value,'$.evaluation_id')=:eval)
                            AND (:aggregate IS NULL OR json_extract(ref.value,'$.aggregate_id')=:aggregate)
                    )
                ) ORDER BY e.id LIMIT :limit
            """
            return _page(db, ["decisions", run_id, evaluation_id, aggregate_id], limit, cursor,
                         sql, {"run": run_id, "eval": evaluation_id, "aggregate": aggregate_id},
                         "decisions", _event_data)[0]

    def get_evaluation(self, run_id, evaluation_id):
        with self.store.transaction() as db:
            params = {"run": run_id, "eid": evaluation_id, "until": _MAX_EVENT}
            row = db.execute(_EVAL_SELECT + " WHERE v.run_id=:run AND v.evaluation_id=:eid",
                             params).fetchone()
            if row is None:
                raise _missing("evaluation", run_id=run_id, evaluation_id=evaluation_id)
            count = db.execute("SELECT count(*) FROM evaluation_objects WHERE run_id=:run "
                               "AND evaluation_id=:eid AND kind='result'", params).fetchone()[0]
            data = _describe(row)
            _prediction_input(db, data)
            return {**data, "result_count": count}

    def evaluation_outcome(self, run_id, evaluation_id):
        """Read a receipt's completion without input provenance."""
        with self.store.transaction() as db:
            row = _evaluation(db, run_id, evaluation_id)
            return _payload(db, row["finished"]) if row["finished"] is not None else None

    def read_evaluation_predictions(self, run_id, evaluation_id):
        """Return the verified bytes supplied to a prediction-based measurement."""
        with self.store.transaction() as db:
            _evaluation(db, run_id, evaluation_id)
            marker = _object(db, run_id, evaluation_id, "measurement", "start", required=False)
            measurement = _payload(db, marker) if marker is not None else {}
            artifact_id = measurement.get("input_artifact")
            if measurement.get("input_kind") != "predictions" or not artifact_id:
                raise _missing("retained prediction input", run_id=run_id, evaluation_id=evaluation_id)
            artifact = self.store.artifacts.get(db, artifact_id)
            target = evaluation_target(db, run_id, evaluation_id)
            digest, _ = self.store.artifacts._file_identity(artifact, "predictions")
            if (_requested_input_kind(target) != "predictions"
                    or artifact["run_id"] != run_id or artifact["kind"] != "input_predictions"
                    or measurement["evaluation_id"] != evaluation_id
                    or ("input_predictions_artifact" in target and artifact_id != target["input_predictions_artifact"])
                    or ("predictions_sha256" in target and digest != target["predictions_sha256"])):
                raise _invalid("Prediction input disagrees with the evaluation", run_id=run_id,
                               evaluation_id=evaluation_id, artifact_id=artifact_id)
            return self.store.artifacts._checked_file(artifact, "predictions", load=True)

    def list_evaluations(self, run_id, *, limit, cursor=None):
        with self.store.transaction() as db:
            self.store.run(db, run_id)
            sql = _EVAL_SELECT + """ WHERE v.run_id=:run AND v.started>:pos AND v.started<=:until
                                     ORDER BY v.started LIMIT :limit"""
            return _page(db, ["evaluations", run_id], limit, cursor, sql, {"run": run_id},
                         "evaluations", _describe)[0]

    def list_derived_evaluations(self, run_id, evaluation_id, *, relation=None, limit, cursor=None):
        with self.store.transaction() as db:
            _evaluation(db, run_id, evaluation_id)
            sql = _EVAL_SELECT + """
                JOIN evaluation_sources d ON d.derived_event=v.started
                WHERE d.source_run=:run AND d.source_eval=:eid
                  AND (:relation IS NULL OR d.relation=:relation)
                  AND v.started>:pos AND v.started<=:until ORDER BY v.started LIMIT :limit
            """
            params = {"run": run_id, "eid": evaluation_id, "relation": relation}
            return _page(db, ["derived", run_id, evaluation_id, relation], limit, cursor, sql,
                         params, "evaluations", _describe)[0]

    def read_results(self, run_id, evaluation_id, *, limit, cursor=None, after=None):
        if cursor is not None and after is not None:
            raise _invalid("Use only one of cursor and after")
        with self.store.transaction() as db:
            evaluation = _evaluation(db, run_id, evaluation_id)
            position = _object(db, run_id, evaluation_id, "result", after) if after is not None else 0
            page, until = self._objects(db, run_id, evaluation_id, "result", limit, cursor, position)
            finished = evaluation["finished"]
            page["evaluation_state"] = (_payload(db, finished)["state"]
                                        if finished is not None and finished <= until else "running")
            return page

    def list_aggregates(self, run_id, evaluation_id, *, limit, cursor=None):
        with self.store.transaction() as db:
            _evaluation(db, run_id, evaluation_id)
            return self._objects(db, run_id, evaluation_id, "aggregate", limit, cursor, 0)[0]

    @staticmethod
    def _objects(db, run, evaluation, kind, limit, cursor, position):
        sql = """SELECT o.event_id AS pos, e.payload AS data
                 FROM evaluation_objects o JOIN events e ON e.id=o.event_id
                 WHERE o.run_id=:run AND o.evaluation_id=:eid AND o.kind=:kind
                   AND o.event_id>:pos AND o.event_id<=:until ORDER BY o.event_id LIMIT :limit"""
        params = {"run": run, "eid": evaluation, "kind": kind}
        return _page(db, [kind, run, evaluation], limit, cursor, sql, params, kind + "s",
                     _event_data, initial_position=position)

    def get_result(self, run_id, evaluation_id, result_id):
        with self.store.transaction() as db:
            return _payload(db, _object(db, run_id, evaluation_id, "result", result_id))

    def get_aggregate(self, run_id, evaluation_id, aggregate_id):
        with self.store.transaction() as db:
            return _payload(db, _object(db, run_id, evaluation_id, "aggregate", aggregate_id))

    def read_aggregate_inputs(self, run_id, evaluation_id, aggregate_id, *, limit, cursor=None):
        with self.store.transaction() as db:
            event_id = _object(db, run_id, evaluation_id, "aggregate", aggregate_id)
            sql = """SELECT position AS pos, reference AS data FROM aggregate_inputs
                     WHERE aggregate_event=:event AND position>:pos ORDER BY position LIMIT :limit"""
            return _page(db, ["inputs", run_id, evaluation_id, aggregate_id], limit, cursor,
                         sql, {"event": event_id}, "inputs", _event_data)[0]

    def list_uses(self, run_id, evaluation_id, *, result_id=None, aggregate_id=None, limit,
                  cursor=None):
        if (result_id is None) == (aggregate_id is None):
            raise _invalid("Specify exactly one of result_id and aggregate_id")
        kind, identifier = ("result", result_id) if result_id is not None else ("aggregate", aggregate_id)
        with self.store.transaction() as db:
            event_id = _object(db, run_id, evaluation_id, kind, identifier)
            sql = """
                SELECT e.id AS pos, e.kind, e.payload AS data FROM events e
                WHERE e.id IN (
                    SELECT aggregate_event FROM aggregate_inputs WHERE input_event=:event
                    UNION SELECT decision_event FROM decision_inputs WHERE aggregate_event=:event
                    UNION SELECT d.id FROM events d WHERE :kind='aggregate' AND d.kind='decision_recorded'
                        AND d.id>:pos AND d.id<=:until AND EXISTS (
                            SELECT 1 FROM json_each(d.payload,'$.evidence') ref
                            WHERE json_extract(ref.value,'$.run_id')=:run
                                AND json_extract(ref.value,'$.evaluation_id')=:eval
                                AND json_extract(ref.value,'$.aggregate_id')=:identifier
                        )
                ) AND e.id>:pos AND e.id<=:until ORDER BY e.id LIMIT :limit
            """
            def describe_use(row):
                data = _event_data(row)
                use = "decision" if row["kind"] == "decision_recorded" else "aggregate"
                name = use + "_id"
                return {"kind": use, "run_id": data["run_id"], "evaluation_id": data["evaluation_id"],
                        name: data[name]}

            return _page(db, ["uses", run_id, evaluation_id, kind, identifier], limit, cursor,
                         sql, {"event": event_id, "kind": kind, "run": run_id, "eval": evaluation_id,
                               "identifier": identifier}, "uses", describe_use)[0]


def _close(store, db, run, evaluation, data):
    event_id = store.event(db, run, "evaluation_finished", data)
    db.execute("UPDATE evaluations SET finished=? WHERE run_id=? AND evaluation_id=?",
               (event_id, run, evaluation))


def fail_open_evaluations(store, db, run_id, reason, *, state="failed"):
    """Finalize orphaned evaluations in the same transaction that releases a run."""
    rows = db.execute("SELECT evaluation_id FROM evaluations WHERE run_id=? AND finished IS NULL",
                      (run_id,)).fetchall()
    for row in rows:
        evaluation_id = row["evaluation_id"]
        data = {"run_id": run_id, "evaluation_id": evaluation_id, "state": state,
                "complete": None, "reason": reason, "aggregate_ids": []}
        _close(store, db, run_id, evaluation_id, data)


def evaluation_summary(db, run_id):
    """Project the latest evaluation by start order for each evaluator."""
    rows = db.execute("""
        WITH starts AS (
            SELECT v.evaluation_id, v.started, v.finished,
                   coalesce(s.payload -> '$.conditions.component', s.payload -> '$.target.component',
                            json_quote('evaluator')) AS component
            FROM evaluations v JOIN events s ON s.id=v.started WHERE v.run_id=:run
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY component ORDER BY started DESC) AS rank,
                   min(started) OVER (PARTITION BY component) AS first_start
            FROM starts
        )
        SELECT r.evaluation_id, r.component,
               CASE WHEN r.finished IS NULL THEN 'running' ELSE f.payload ->> '$.state' END AS state,
               f.payload -> '$.complete' AS complete,
               s.payload -> '$.target.checkpoint_id' AS checkpoint_id,
               coalesce(prep.payload -> '$.target.progress', s.payload -> '$.target.progress') AS progress,
               coalesce(s.payload -> '$.conditions.split', s.payload -> '$.target.split') AS split,
               coalesce(prep.payload -> '$.target.metric', s.payload -> '$.target.metric') AS metric,
               coalesce(f.payload -> '$.result.selection', s.payload -> '$.target.selection',
                        s.payload -> '$.conditions.selection') AS selection
        FROM ranked r JOIN events s ON s.id=r.started
        LEFT JOIN events f ON f.id=r.finished
        LEFT JOIN evaluation_objects p ON p.run_id=:run AND p.evaluation_id=r.evaluation_id
             AND p.kind='preparation' AND p.object_id='input'
        LEFT JOIN events prep ON prep.id=p.event_id
        WHERE r.rank=1 ORDER BY r.first_start
    """, {"run": run_id})
    summary = []
    for row in rows:
        eid = row["evaluation_id"]
        item = {"evaluation_id": eid, "state": row["state"]}
        for field in ("component", "complete", "checkpoint_id", "progress", "split"):
            item[field] = json.loads(row[field]) if row[field] is not None else None
        if row["metric"] not in (None, "null"):
            item["metric"] = json.loads(row["metric"])
        if row["selection"] is not None:
            item["selection"] = json.loads(row["selection"])
        aggregates = db.execute("""
            SELECT o.object_id, e.payload -> '$.value', e.payload -> '$.provisional'
            FROM evaluation_objects o JOIN events e ON e.id=o.event_id
            WHERE o.run_id=? AND o.evaluation_id=? AND o.kind='aggregate' ORDER BY o.event_id
        """, (run_id, eid))
        item["aggregates"] = [{"aggregate_id": key, "value": json.loads(value),
                               "provisional": json.loads(provisional)} for key, value, provisional in aggregates]
        summary.append(item)
    return summary
