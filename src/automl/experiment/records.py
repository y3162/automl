"""Read the contract's fact records and the blobs attached to their results."""

from collections import defaultdict

from .values import Error, digest_text, integer, invalid, nonempty, object_fields, stored_json


_ITEMS = {
    "run": ("runs", ("run_id",)),
    "checkpoint": ("checkpoints", ("checkpoint_id",)),
    "version": ("versions", ("version_id",)),
    "sample": ("samples", ("version_id", "sample_id")),
    "evaluation": ("evaluations", ("evaluation_id",)),
    "evaluation_blob": ("evaluation_blobs", ("evaluation_id", "name")),
    "measurement": ("measurements", ("evaluation_id", "version_id", "sample_id")),
    "usage": ("usages", ("run_id", "process", "position")),
    "log": ("logs", ("log_id",)),
    "judgment": ("judgments", ("judgment_id",)),
}

# Each list has a fixed order and either covers the project or belongs to one run.
_LISTS = {
    "runs": ("id", ()),
    "versions": ("commit_order", ()),
    "judgments": ("id", ()),
    "checkpoints": ("id", ("run_id",)),
    "usages": ("rowid", ("run_id",)),
    "evaluations": ("id", ("run_id",)),
    "logs": ("id", ("run_id",)),
}

RECORD_KEYS = {name: keys for name, (_, keys) in (_ITEMS | _LISTS).items()}

_ID_NAMES = {
    "runs": "run_id",
    "checkpoints": "checkpoint_id",
    "evaluations": "evaluation_id",
    "logs": "log_id",
    "judgments": "judgment_id",
}

_JSON_FIELDS = {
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

_CHILDREN = {
    "run": (
        ("stages", _STAGE_ORDER),
        ("components", "name"),
        ("initial_components", "component_name"),
        ("packages", "distribution"),
    ),
    "checkpoint": (("checkpoint_extents", "process"),),
    "version": (("version_inputs", "ordinal"), ("samples", "sample_id")),
    "sample": (("sample_inputs", _SAMPLE_INPUT_ORDER),),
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
}


def normalize_read(*, record=None, **selectors):
    """Return the exact selectors that identify a public read."""
    record = nonempty(record, "record")
    if record not in RECORD_KEYS:
        raise invalid(f"Read record {record!r} is unknown.")
    keys = RECORD_KEYS[record]
    object_fields(selectors, f"read {record}", required=keys)
    for key in keys:
        if key in _ID_NAMES.values() or key in {"position", "process"}:
            integer(selectors[key], key, minimum=0 if key == "process" else 1)
        else:
            nonempty(selectors[key], key)
    return {"record": record, **selectors}


def _select(conn, table, selectors, *, order=None):
    # SQL identifiers and order expressions come exclusively from the record definitions.
    id_name = _ID_NAMES.get(table)
    terms = [f"{'id' if key == id_name else key} = ?" for key in selectors]
    query = f"SELECT * FROM {table}"
    if terms:
        query += " WHERE " + " AND ".join(terms)
    if order is not None:
        query += " ORDER BY " + order
    return conn.execute(query, tuple(selectors.values()))


def _decode_row(table, row):
    payload = dict(row)
    if table in _ID_NAMES:
        payload[_ID_NAMES[table]] = payload.pop("id")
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


def _nest_rows(parents, children, child_name, parent_key):
    groups = defaultdict(list)
    for child in children:
        groups[child[parent_key]].append(child)
    for parent in parents:
        parent[child_name] = groups[parent[parent_key]]


def read_payload(conn, arguments):
    """Read one record with its children, or one list of table rows."""
    record = arguments["record"]
    selectors = {key: arguments[key] for key in RECORD_KEYS[record]}
    if record in _LISTS:
        if selectors:
            _one(conn, "runs", selectors, "run")
        order, _ = _LISTS[record]
        return {record: _many(conn, record, selectors, order)}

    table, _ = _ITEMS[record]
    payload = _one(conn, table, selectors, record)
    for child, order in _CHILDREN.get(record, ()):
        payload[child] = _many(conn, child, selectors, order)
    if record == "version":
        inputs = _many(conn, "sample_inputs", selectors, "sample_id, " + _SAMPLE_INPUT_ORDER)
        _nest_rows(payload["samples"], inputs, "sample_inputs", "sample_id")
    elif record == "evaluation":
        inputs = _many(conn, "aggregate_inputs", selectors, "ordinal, " + _MEASUREMENT_ORDER)
        _nest_rows(payload["aggregates"], inputs, "aggregate_inputs", "ordinal")
    return payload


def result_blobs(database, conn, arguments, payload):
    """Resolve the requested digests while holding the record transaction open."""
    record = arguments["record"]
    field = _BLOB_FIELDS.get(record)
    if field is None:
        return {}
    if field not in payload:
        raise Error("invalid_store", f"The stored {record} result is missing {field}.")
    digest = payload[field]
    if digest is None and record in {"checkpoint", "sample"}:
        return {}
    try:
        digest_text(digest, field)
    except Error as error:
        raise Error("invalid_store", f"The stored {record} has an invalid {field}.") from error
    # An earlier receipt can outlive its checkpoint's state reference.
    content = database.read_blob(digest, db=conn) if database.retained(conn, digest) else None
    return {digest: content}
