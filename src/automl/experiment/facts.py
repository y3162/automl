"""Write data versions, usage, checkpoints, and logs under the writer's transaction."""

from .database import blob_digest
from .db_result import allocate_ids
from .records import _select, read_payload, start_arguments
from .values import (
    Error,
    digest_bytes,
    digest_text,
    integer,
    invalid,
    json_text,
    nonempty,
    object_fields,
)


RESERVED_LOGS = frozenset({"stdout", "stderr", "evaluators"})
_REFERENCE_BATCH_SIZE = 16384


def _array(value, field):
    if not isinstance(value, list):
        raise invalid(f"{field} must be an array.")
    return value


def _parent_id(value, field, expected):
    if field in value and value[field] != expected:
        raise invalid(f"{field} must match the enclosing record.")


def _unique(records, fields, name):
    keys = {tuple(record[field] for field in fields) for record in records}
    if len(keys) != len(records):
        raise invalid(f"{name} must have unique {', '.join(fields)} values.")


def _version_input(version_id, value):
    object_fields(
        value, "Version input", required=("ordinal", "kind"),
        optional=("version_id", "input_version_id", "corpus_id", "corpus_digest"),
    )
    _parent_id(value, "version_id", version_id)
    ordinal = integer(value["ordinal"], "Version input ordinal")
    kind = value["kind"]
    input_id = value.get("input_version_id")
    corpus_id = value.get("corpus_id")
    corpus_digest = value.get("corpus_digest")
    if kind == "version":
        nonempty(input_id, "Input version ID")
        if corpus_id is not None or corpus_digest is not None:
            raise invalid("A version input may only specify input_version_id.")
    elif kind == "corpus":
        nonempty(corpus_id, "Corpus ID")
        digest_text(corpus_digest, "Corpus digest")
        if input_id is not None:
            raise invalid("A corpus input may only specify corpus_id and corpus_digest.")
    else:
        raise invalid("Version input kind must be version or corpus.")
    return {
        "version_id": version_id,
        "ordinal": ordinal,
        "kind": kind,
        "input_version_id": input_id,
        "corpus_id": corpus_id,
        "corpus_digest": corpus_digest,
    }


def _sample_input(version_id, sample_id, value):
    object_fields(
        value, "Sample input", required=("input_ordinal", "external_sample_id"),
        optional=("version_id", "sample_id"),
    )
    _parent_id(value, "version_id", version_id)
    _parent_id(value, "sample_id", sample_id)
    return {
        "version_id": version_id,
        "sample_id": sample_id,
        "input_ordinal": integer(value["input_ordinal"], "Sample input ordinal"),
        "external_sample_id": nonempty(value["external_sample_id"], "External sample ID"),
    }


def _sample(version_id, kind, value, blobs):
    required = ["sample_id", "split", "sample_inputs"]
    optional = ["version_id"]
    if kind == "bytes":
        required.append("content")
    else:
        optional.append("digest")
    object_fields(value, "Sample", required=required, optional=optional)
    _parent_id(value, "version_id", version_id)
    sample_id = nonempty(value["sample_id"], "Sample ID")
    split = nonempty(value["split"], "Sample split")
    digest = None
    if kind == "bytes":
        content = value["content"]
        digest = digest_bytes(content, "Sample content")
        blobs[digest] = content
    elif value.get("digest") is not None:
        raise invalid("A recipe sample cannot retain a content digest.")
    inputs = [
        _sample_input(version_id, sample_id, item)
        for item in _array(value["sample_inputs"], "Sample inputs")
    ]
    _unique(inputs, ("input_ordinal", "external_sample_id"), "Sample inputs")
    inputs.sort(key=lambda item: (item["input_ordinal"], item["external_sample_id"]))
    return {
        "version_id": version_id,
        "sample_id": sample_id,
        "split": split,
        "digest": digest,
        "sample_inputs": inputs,
    }


def _version(value):
    object_fields(
        value, "Version", required=("version_id", "kind", "version_inputs", "samples"),
        optional=("recipe", "criteria"),
    )
    version_id = nonempty(value["version_id"], "Version ID")
    kind = value["kind"]
    if kind not in ("recipe", "bytes"):
        raise invalid("Version kind must be recipe or bytes.")
    payload = {"version_id": version_id, "kind": kind}
    if kind == "recipe":
        object_fields(
            value, "Recipe version",
            required=("version_id", "kind", "version_inputs", "samples", "recipe", "criteria"),
        )
        payload.update(recipe=value["recipe"], criteria=value["criteria"])
    elif "recipe" in value or "criteria" in value:
        raise invalid("A byte version cannot have a recipe or criteria.")
    inputs = [
        _version_input(version_id, item)
        for item in _array(value["version_inputs"], "Version inputs")
    ]
    _unique(inputs, ("ordinal",), "Version inputs")
    blobs = {}
    samples = [
        _sample(version_id, kind, item, blobs) for item in _array(value["samples"], "Samples")
    ]
    _unique(samples, ("sample_id",), "Samples")
    payload["version_inputs"] = sorted(inputs, key=lambda item: item["ordinal"])
    payload["samples"] = sorted(samples, key=lambda item: item["sample_id"])
    return payload, blobs


def require_sample(db, version_id, sample_id):
    selectors = {"version_id": version_id, "sample_id": sample_id}
    if _select(db, "samples", selectors, columns="1").fetchone() is None:
        raise Error("not_found", f"Sample {sample_id!r} in version {version_id!r} does not exist.")


def _require_sample_references(db, references):
    if not references:
        return
    missing = db.execute(
        """WITH supplied(versions, sample_ids) AS (SELECT ?::VARCHAR[], ?::VARCHAR[]),
           refs AS (
               SELECT unnest(versions) AS version_id, unnest(sample_ids) AS sample_id,
                      generate_subscripts(versions, 1) AS input_order
               FROM supplied
           )
           SELECT refs.version_id, refs.sample_id
           FROM refs ANTI JOIN samples USING (version_id, sample_id)
           ORDER BY input_order LIMIT 1""",
        tuple(zip(*references, strict=True)),
    ).fetchone()
    if missing is not None:
        require_sample(db, *missing)


def _check_corpus_declarations(db, run_id, version):
    corpus_ids = {item["corpus_id"] for item in version["version_inputs"] if item["kind"] == "corpus"}
    if corpus_ids:
        declared = {item["corpus_id"] for item in start_arguments(db, run_id)["external_corpora"]}
        if not corpus_ids <= declared:
            names = ", ".join(repr(name) for name in sorted(corpus_ids - declared))
            raise invalid(f"The run's start request must declare corpora {names}.")


def _check_version_references(db, version):
    inputs = {item["ordinal"]: item for item in version["version_inputs"]}
    for item in inputs.values():
        input_id = item["input_version_id"]
        if item["kind"] == "version" and db.execute(
            "SELECT 1 FROM versions WHERE version_id = ?", (input_id,)
        ).fetchone() is None:
            raise Error("not_found", f"Input version {input_id!r} does not exist.")
    references = []
    for sample in version["samples"]:
        for reference in sample["sample_inputs"]:
            item = inputs.get(reference["input_ordinal"])
            if item is None:
                # Report an earlier missing sample before this bad ordinal.
                _require_sample_references(db, references)
                raise invalid("Sample input ordinal must identify an input of the same version.")
            if item["kind"] == "version":
                references.append((item["input_version_id"], reference["external_sample_id"]))
                if len(references) == _REFERENCE_BATCH_SIZE:
                    _require_sample_references(db, references)
                    references.clear()
    _require_sample_references(db, references)


def register_version(database, db, run_id, component_name, version):
    """Return the version ID and retain the original registrar on repeat submissions."""
    payload, blobs = _version(version)

    def publish():
        for content in blobs.values():
            database.put_blob(db, content)

    def verify_reused():
        for digest in blobs:
            database.require_blob(db, digest)

    return register_prepared_version(db, run_id, component_name, payload, publish, verify_reused=verify_reused)


def register_prepared_version(db, run_id, component_name, payload, publish, *, verify_reused):
    """Compare or insert a normalized version and publish prepared bytes as needed."""
    nonempty(component_name, "Data component name")
    component = db.execute(
        "SELECT role FROM components WHERE run_id = ? AND name = ?", (run_id, component_name)
    ).fetchone()
    if component is None or component["role"] != "data":
        raise invalid("Version registration requires a data component of this run.")
    version_id = payload["version_id"]
    recipe = json_text(payload["recipe"]) if "recipe" in payload else None
    criteria = json_text(payload["criteria"]) if "criteria" in payload else None
    present = db.execute("SELECT 1 FROM versions WHERE version_id = ?", (version_id,)).fetchone() is not None
    if not present or payload["kind"] == "recipe":
        _check_corpus_declarations(db, run_id, payload)
    if present:
        previous = read_payload(db, {"record": "version", "version_id": version_id})
        for field in ("commit_order", "run_id", "component_name"):
            del previous[field]
        if json_text(previous) != json_text(payload):
            raise invalid(f"Version {version_id!r} already has different content.")
        verify_reused()
        return version_id

    _check_version_references(db, payload)
    publish()
    db.execute(
        "INSERT INTO versions (commit_order, version_id, run_id, component_name, kind, recipe, criteria) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (allocate_ids(db, "versions"), version_id, run_id, component_name, payload["kind"], recipe, criteria),
    )
    db.executemany(
        "INSERT INTO version_inputs (version_id, ordinal, kind, input_version_id, corpus_id, corpus_digest) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ((version_id, item["ordinal"], item["kind"], item["input_version_id"], item["corpus_id"], item["corpus_digest"])
         for item in payload["version_inputs"]),
    )
    samples = payload["samples"]
    first_sample = allocate_ids(db, "samples", len(samples))
    db.executemany(
        "INSERT INTO samples (commit_order, version_id, sample_id, split, digest) VALUES (?, ?, ?, ?, ?)",
        ((order, version_id, sample["sample_id"], sample["split"], sample["digest"])
         for order, sample in enumerate(samples, first_sample)),
    )
    inputs = (reference for sample in samples for reference in sample["sample_inputs"])
    first_input = allocate_ids(db, "sample_inputs", sum(len(sample["sample_inputs"]) for sample in samples))
    db.executemany(
        """INSERT INTO sample_inputs (commit_order, version_id, sample_id, input_ordinal, external_sample_id)
           VALUES (?, ?, ?, ?, ?)""",
        ((order, version_id, item["sample_id"], item["input_ordinal"], item["external_sample_id"])
         for order, item in enumerate(inputs, first_input)),
    )
    return version_id


_OMITTED = object()


def record_usage(_database, db, run_id, process, position, version_id, sample_id, conditions=_OMITTED):
    """Append the next position or accept an identical retry of an old one."""
    process = integer(process, "Usage process", minimum=0)
    position = integer(position, "Usage position", minimum=1)
    version_id = nonempty(version_id, "Usage version ID")
    sample_id = nonempty(sample_id, "Usage sample ID")
    conditions = json_text({} if conditions is _OMITTED else conditions)
    head = db.execute(
        "SELECT position FROM usage_heads WHERE run_id = ? AND process = ?", (run_id, process)
    ).fetchone()
    if head is None or position != head["position"] + 1:
        existing = db.execute(
            "SELECT version_id, sample_id, conditions FROM usages "
            "WHERE run_id = ? AND process = ? AND position = ?", (run_id, process, position)
        ).fetchone()
        if existing is not None:
            if tuple(existing) != (version_id, sample_id, conditions):
                raise invalid(f"Usage process {process} position {position} already has different content.")
            return
        # The lower bound skips groups preceding the proposed predecessor.
        previous_position = db.execute(
            "SELECT MAX(position) FROM usages WHERE run_id = ? AND process = ? AND position >= ?",
            (run_id, process, position - 1),
        ).fetchone()[0]
        if position != (previous_position or 0) + 1:
            raise invalid(f"Usage position must immediately follow the recorded usage of process {process}.")
    require_sample(db, version_id, sample_id)
    db.execute(
        "INSERT INTO usages (commit_order, run_id, process, position, version_id, sample_id, conditions) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (allocate_ids(db, "usages"), run_id, process, position, version_id, sample_id, conditions),
    )
    db.execute(
        """INSERT INTO usage_heads (run_id, process, position) VALUES (?, ?, ?)
           ON CONFLICT (run_id, process) DO UPDATE SET position = excluded.position""",
        (run_id, process, position),
    )


def record_checkpoint(database, db, run_id, ordinal, progress, state, extents, *, observed_blobs=None):
    """Record state and the trainer's corresponding inclusive usage boundaries."""
    ordinal = integer(ordinal, "Checkpoint ordinal")
    progress = json_text(progress)
    digest = blob_digest(state, "Checkpoint state")
    ends = {}
    for extent in _array(extents, "Checkpoint extents"):
        object_fields(extent, "Checkpoint extent", required=("process", "end_position"))
        process = integer(extent["process"], "Checkpoint extent process", minimum=0)
        end = integer(extent["end_position"], "Checkpoint extent end position", minimum=1)
        if process in ends:
            raise invalid("Checkpoint extents must have unique process numbers.")
        ends[process] = end
    ordered_ends = sorted(ends.items())

    existing = db.execute(
        "SELECT id, progress, original_state_digest, state_digest FROM checkpoints WHERE run_id = ? AND ordinal = ?",
        (run_id, ordinal)
    ).fetchone()
    if existing is not None:
        original_ends = [tuple(row) for row in db.execute(
            "SELECT process, end_position FROM checkpoint_extents WHERE checkpoint_id = ? ORDER BY process",
            (existing["id"],)
        )]
        if (existing["progress"], existing["original_state_digest"], original_ends) != (
            progress, digest, ordered_ends
        ):
            raise invalid(f"Checkpoint ordinal {ordinal} already has different content.")
        if existing["state_digest"] is not None:
            if existing["state_digest"] != digest:
                raise Error("invalid_store", "The retained checkpoint digest disagrees with its original digest.")
            database.require_blob(db, digest, observed_blobs=observed_blobs)
        return existing["id"]

    for process, end in ordered_ends:
        count = db.execute(
            "SELECT COUNT(*) FROM usages WHERE run_id = ? AND process = ? AND position <= ?",
            (run_id, process, end)
        ).fetchone()[0]
        if count != end:
            raise invalid(f"Checkpoint extent for process {process} requires usage through position {end}.")
    database.put_blob(db, state, observed_blobs=observed_blobs)
    checkpoint_id = allocate_ids(db, "checkpoints")
    db.execute(
        "INSERT INTO checkpoints (id, run_id, ordinal, original_state_digest, state_digest, progress) "
        "VALUES (?, ?, ?, ?, ?, ?)", (checkpoint_id, run_id, ordinal, digest, digest, progress)
    )
    db.executemany(
        "INSERT INTO checkpoint_extents (checkpoint_id, process, end_position) VALUES (?, ?, ?)",
        ((checkpoint_id, process, end) for process, end in ordered_ends),
    )
    return checkpoint_id


def record_log(database, db, run_id, name, content, *, reserved=False, observed_blobs=None):
    nonempty(name, "Log name")
    if name in RESERVED_LOGS and not reserved:
        raise invalid(f"Log name {name!r} is reserved for the writer.")
    digest = blob_digest(content, "Log content")
    existing = db.execute("SELECT id, digest FROM logs WHERE run_id = ? AND name = ?", (run_id, name)).fetchone()
    if existing is not None:
        if existing["digest"] != digest:
            raise invalid(f"Log {name!r} already has different content.")
        database.require_blob(db, digest, observed_blobs=observed_blobs)
        return existing["id"]
    database.put_blob(db, content, observed_blobs=observed_blobs)
    log_id = allocate_ids(db, "logs")
    db.execute(
        "INSERT INTO logs (id, run_id, name, digest) VALUES (?, ?, ?, ?)", (log_id, run_id, name, digest)
    )
    return log_id
