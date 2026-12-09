"""Read the contract's fact records and the blobs attached to their results."""

from collections import defaultdict

from .values import Error, digest_text, integer, invalid, nonempty, object_fields, stored_json


_ITEMS = {
    "run": ("runs", ("run_id",)),
    "checkpoint": ("checkpoints", ("checkpoint_id",)),
    "version": ("versions", ("version_id",)),
    "sample": ("samples", ("version_id", "sample_id")),
    "evaluation": ("evaluations", ("evaluation_id",)),
    "evaluation_call": ("evaluation_calls", ("evaluation_call_id",)),
    "evaluation_blob": ("evaluation_blobs", ("evaluation_id", "name")),
    "measurement": ("measurements", ("evaluation_id", "version_id", "sample_id")),
    "aggregate": ("aggregates", ("evaluation_id", "ordinal")),
    "usage": ("usages", ("run_id", "process", "position")),
    "log": ("logs", ("log_id",)),
    "launch_diagnostic": ("runs", ("run_id",)),
    "judgment": ("judgments", ("judgment_id",)),
}

# Each list has an append-ordered key and optionally belongs to a parent record.
_LISTS = {
    "runs": ("id", None),
    "versions": ("commit_order", None),
    "judgments": ("id", None),
    "checkpoints": ("id", "run"),
    "usages": ("commit_order", "run"),
    "evaluations": ("id", "run"),
    "evaluation_calls": ("id", "run"),
    "logs": ("id", "run"),
    "samples": ("commit_order", "version"),
    "sample_inputs": ("commit_order", "sample"),
    "measurements": ("commit_order", "evaluation"),
    "aggregates": ("commit_order", "evaluation"),
    "aggregate_inputs": ("commit_order", "aggregate"),
    "evaluation_blobs": ("commit_order", "evaluation"),
}

_RUN_CONTROL_KEYS = {"run_control": ("run_id",), "run_control_history": ("run_id",)}
RECORD_KEYS = _RUN_CONTROL_KEYS | {name: keys for name, (_, keys) in _ITEMS.items()} | {
    name: _ITEMS[parent][1] if parent is not None else ()
    for name, (_, parent) in _LISTS.items()
}
PAGE_KEYS = ("after", "through", "limit")
_DEFAULT_LIMIT = 100

_ID_NAMES = {
    "runs": "run_id",
    "checkpoints": "checkpoint_id",
    "evaluations": "evaluation_id",
    "evaluation_calls": "evaluation_call_id",
    "logs": "log_id",
    "judgments": "judgment_id",
}

_JSON_FIELDS = {
    "runs": ("execution_environment",),
    "environment_observations": ("files",),
    "stages": ("reason",),
    "components": ("settings",),
    "checkpoints": ("progress",),
    "versions": ("recipe", "criteria"),
    "usages": ("conditions",),
    "measurements": ("value",),
    "aggregates": ("value",),
}

_STAGE_ORDER = "CASE kind WHEN 'train' THEN 0 WHEN 'evaluate' THEN 1 ELSE 2 END, kind"
_SAMPLE_INPUT_ORDER = "input_ordinal, external_sample_id"
_MEASUREMENT_ORDER = "version_id, sample_id"
_AGGREGATE_INPUT_ORDER = "measurement_evaluation_id, " + _MEASUREMENT_ORDER

_CHILDREN = {
    "run": (
        ("stages", _STAGE_ORDER),
        ("components", "name"),
        ("initialization_inputs", "component_name, checkpoint_id"),
        ("packages", "distribution"),
        ("environment_observations", "ordinal"),
    ),
    "checkpoint": (("checkpoint_extents", "process"),),
    "version": (("version_inputs", "ordinal"), ("samples", "sample_id")),
    "sample": (("sample_inputs", _SAMPLE_INPUT_ORDER),),
    "aggregate": (("aggregate_inputs", _AGGREGATE_INPUT_ORDER),),
    "evaluation": (
        ("measurements", _MEASUREMENT_ORDER),
        ("aggregates", "ordinal"),
        ("evaluation_blobs", "name"),
    ),
    "judgment": (("judgment_evidence", "kind, target_id"),),
}

_BLOB_FIELDS = {
    "run": "source_digest",
    "checkpoint": "state_digest",
    "sample": "digest",
    "evaluation_blob": "digest",
    "log": "digest",
    "launch_diagnostic": "traceback_digest",
}


def normalize_read(*, record=None, **selectors):
    """Return the exact selectors that identify a public read."""
    record = nonempty(record, "record")
    if record not in RECORD_KEYS:
        raise invalid(f"Read record {record!r} is unknown.")
    keys = RECORD_KEYS[record]
    optional = PAGE_KEYS if record in _LISTS or record == "run_control_history" else ()
    if record == "usages":
        optional += ("process",)
    object_fields(selectors, f"read {record}", required=keys, optional=optional)
    for key, value in selectors.items():
        if key in PAGE_KEYS:
            continue
        if key in _ID_NAMES.values() or key in {"position", "process"}:
            integer(value, key, minimum=0 if key == "process" else 1)
        elif key == "ordinal":
            integer(value, key)
        else:
            nonempty(value, key)
    if any(key in selectors for key in PAGE_KEYS):
        selectors["after"] = integer(selectors.get("after", 0), "after", minimum=0)
        selectors["limit"] = integer(selectors.get("limit", _DEFAULT_LIMIT), "limit", minimum=1)
        through = selectors.get("through")
        selectors["through"] = None if through is None else integer(through, "through", minimum=0)
    return {"record": record, **selectors}


def _select(conn, table, selectors, *, columns="*", order=None, key=None,
            after=None, through=None, limit=None):
    # SQL identifiers and order expressions come exclusively from the record definitions.
    id_name = _ID_NAMES.get(table)
    source = table
    parameters = []
    if table in {"samples", "sample_inputs"} and "sample_id" in selectors:
        # DuckDB's ART scan applies to one indexed predicate. Keep the
        # version and ordering bounds outside this unbounded sample lookup.
        selectors = dict(selectors)
        parameters.append(selectors.pop("sample_id"))
        source = f"(SELECT * FROM {table} WHERE sample_id = ? OFFSET 0) AS by_sample"
    terms = [f"{'id' if key == id_name else key} = ?" for key in selectors]
    parameters.extend(selectors.values())
    if after is not None:
        terms.append(f"{key} > ?")
        parameters.append(after)
    if through is not None:
        terms.append(f"{key} <= ?")
        parameters.append(through)
    query = f"SELECT {columns} FROM {source}"
    if terms:
        query += " WHERE " + " AND ".join(terms)
    if order is not None:
        query += " ORDER BY " + order
    if limit is not None:
        query += " LIMIT ?"
        parameters.append(limit)
    return conn.execute(query, parameters)


def _decode_row(table, row):
    payload = dict(row)
    if table in _ID_NAMES:
        payload[_ID_NAMES[table]] = payload.pop("id")
    if table != "versions":
        payload.pop("commit_order", None)
    if table == "runs":
        payload.pop("launch_id", None)
    for field in _JSON_FIELDS.get(table, ()):
        encoded = payload.pop(field)
        if encoded is None:
            continue
        payload[field] = stored_json(encoded, f"{table}.{field}")
    return payload


def _one(conn, table, selectors, record):
    row = _select(conn, table, selectors).fetchone()
    if row is None:
        raise Error("not_found", f"The requested {record} does not exist.")
    return _decode_row(table, row)


def _many(conn, table, selectors, order):
    return [_decode_row(table, row) for row in _select(conn, table, selectors, order=order)]


def read_stages(conn, run_id):
    return _many(conn, "stages", {"run_id": run_id}, _STAGE_ORDER)


def start_arguments(conn, run_id):
    receipt = conn.execute(
        """SELECT requests.arguments FROM runs JOIN requests ON requests.request_id = runs.start_request_id
           WHERE runs.id = ? AND requests.operation = 'start'""",
        (run_id,),
    ).fetchone()
    if receipt is None:
        raise Error("invalid_store", f"Run {run_id} lacks a start receipt.")
    return stored_json(receipt["arguments"], "start arguments")


def external_corpus_path(conn, run_id, corpus_id):
    nonempty(corpus_id, "External corpus ID")
    for entry in start_arguments(conn, run_id)["external_corpora"]:
        if entry["corpus_id"] == corpus_id:
            return entry["path"]
    raise invalid(f"The run's start request must declare corpus {corpus_id!r}.")


def _nest_rows(parents, children, child_name, parent_key):
    groups = defaultdict(list)
    for child in children:
        groups[child[parent_key]].append(child)
    for parent in parents:
        parent[child_name] = groups[parent[parent_key]]


def _list_payload(conn, record, selectors, arguments):
    key, parent = _LISTS[record]
    if parent is not None:
        table, fields = _ITEMS[parent]
        parent_selectors = {name: selectors[name] for name in fields}
        if _select(conn, table, parent_selectors, columns="1").fetchone() is None:
            raise Error("not_found", f"The requested {parent} does not exist.")
    if record == "usages" and "process" in arguments:
        selectors["process"] = arguments["process"]
        key = "position"
    if "limit" not in arguments:
        return {record: _many(conn, record, selectors, key)}

    # The head and the page belong to the same transaction snapshot. Resolve the
    # greatest selected key below the ceiling, since allocations can have gaps.
    head = _select(conn, record, selectors, columns=key, key=key, order=f"{key} DESC",
                   through=arguments["through"], limit=1).fetchone()
    through = head[key] if head is not None else 0
    rows = _select(conn, record, selectors, key=key, order=key, after=arguments["after"],
                   through=through, limit=arguments["limit"]).fetchall()
    next_after = rows[-1][key] if rows and rows[-1][key] < through else None
    return {record: [_decode_row(record, row) for row in rows],
            "page": {"through": through, "next_after": next_after}}


def _launch_diagnostic(conn, run_id):
    row = conn.execute(
        """SELECT runs.launch_id, stages.reason
           FROM runs JOIN stages ON stages.run_id = runs.id
           WHERE runs.id = ? AND stages.state = 'skipped'
             AND stages.kind = CASE runs.plan WHEN 'evaluate' THEN 'evaluate' ELSE 'train' END""",
        (run_id,),
    ).fetchone()
    reason = None
    if row is not None and row["reason"] is not None:
        reason = stored_json(row["reason"], "launch diagnostic stage reason")
    if not isinstance(reason, dict) or "launch_diagnostic" not in reason:
        raise Error("not_found", f"Run {run_id} has no recorded writer launch diagnostic.")

    payload = reason["launch_diagnostic"]
    if (
        not isinstance(payload, dict) or payload.get("origin") != "writer"
        or type(payload.get("run_id")) is not int or payload["run_id"] != run_id
        or payload.get("launch_id") != row["launch_id"]
    ):
        raise Error("invalid_store", f"The diagnostic for run {run_id} has an invalid writer identity.")
    status = payload.get("traceback_status")
    log_id = payload.get("traceback_log_id")
    digest = payload.get("traceback_digest")
    if status == "saved" and type(log_id) is int and 1 <= log_id < 2**63:
        log = conn.execute(
            "SELECT name, digest FROM logs WHERE id = ? AND run_id = ?", (log_id, run_id),
        ).fetchone()
        if log is not None and log["name"] == "writer.launch_traceback" and log["digest"] == digest:
            return payload
    elif status in ("capture_failed", "storage_failed") and log_id is None and digest is None:
        return payload
    raise Error("invalid_store", f"The traceback reference for run {run_id} is invalid.")


def read_payload(conn, arguments):
    """Read one record with its children, or one list of table rows."""
    record = arguments["record"]
    selectors = {key: arguments[key] for key in RECORD_KEYS[record]}
    if record in _LISTS:
        return _list_payload(conn, record, selectors, arguments)
    if record == "launch_diagnostic":
        return _launch_diagnostic(conn, selectors["run_id"])
    if record in _RUN_CONTROL_KEYS:
        from . import administration

        if record == "run_control":
            return administration.inspect_run(conn, selectors["run_id"])
        return administration.history(conn, selectors["run_id"], arguments)

    table, _ = _ITEMS[record]
    payload = _one(conn, table, selectors, record)
    for child, order in _CHILDREN.get(record, ()):
        payload[child] = _many(conn, child, selectors, order)
    if record == "run":
        from .acceptance import accepted_evaluation_input
        from .administration import recovery_request_id

        recovery = recovery_request_id(conn, selectors["run_id"])
        if recovery is not None:
            payload["recovery_request_id"] = recovery
        accepted = start_arguments(conn, selectors["run_id"])
        payload["external_corpora"] = accepted["external_corpora"]
        payload["accepted_evaluation_input"] = accepted_evaluation_input(accepted)
    elif record == "version":
        inputs = _many(conn, "sample_inputs", selectors, "sample_id, " + _SAMPLE_INPUT_ORDER)
        _nest_rows(payload["samples"], inputs, "sample_inputs", "sample_id")
    elif record == "evaluation":
        inputs = _many(conn, "aggregate_inputs", selectors, "ordinal, " + _AGGREGATE_INPUT_ORDER)
        _nest_rows(payload["aggregates"], inputs, "aggregate_inputs", "ordinal")
    return payload


def result_blobs(database, conn, arguments, payload, *, observed_reads=None):
    """Resolve digests against this snapshot's retention references."""
    record = arguments["record"]
    field = _BLOB_FIELDS.get(record)
    if field is None:
        return {}
    if field not in payload:
        raise Error("invalid_store", f"The stored {record} result is missing {field}.")
    digest = payload[field]
    if digest is None and record in {"checkpoint", "sample", "launch_diagnostic"}:
        return {}
    try:
        digest_text(digest, field)
    except Error as error:
        raise Error("invalid_store", f"The stored {record} has an invalid {field}.") from error
    # An earlier receipt can outlive its checkpoint's state reference.
    content = None
    if database.retained(conn, digest):
        content = database.read_blob(digest, db=conn, observed_reads=observed_reads)
    return {digest: content}
