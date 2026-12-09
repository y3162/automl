"""Prepare frozen sources and accept validated starts."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from automl.paths import store_work_directory

from .database import PreparedBlob
from .db_result import allocate_ids
from .facts import register_prepared_version
from .lifecycle import now
from .measurement import normalize_input, require_checkpoint, validate_input
from .source import capture_source, resolve_external_corpora, verify_components
from .values import (
    ACTIVE,
    TERMINAL,
    Error,
    digest_bytes,
    integer,
    invalid,
    json_text,
    nonempty,
    object_fields,
)

_OMITTED = object()
_STAGES = {
    "train": ("train",),
    "evaluate": ("evaluate",),
    "train_then_evaluate": ("train", "evaluate"),
}
_ROLES = ("data", "transform", "model", "trainer", "evaluator")


def _array(value, field):
    if not isinstance(value, list):
        raise invalid(f"{field} must be an array.")
    return value


def _components(value):
    result = []
    for item in _array(value, "components"):
        object_fields(item, "Component", required=("name", "role", "class_name"), optional=("settings",))
        settings = item.get("settings", {})
        if not isinstance(settings, dict):
            raise invalid("Component settings must be a JSON object.")
        result.append({
            "name": nonempty(item["name"], "Component name"),
            "role": nonempty(item["role"], "Component role"),
            "class_name": nonempty(item["class_name"], "Component class_name"),
            "settings": settings,
        })
    return sorted(result, key=lambda item: item["name"])


def _initialization_inputs(value):
    if value is _OMITTED:
        return []
    result = []
    seen = set()
    for item in _array(value, "initialization_inputs"):
        object_fields(item, "Initialization input", required=("checkpoint_id", "component_name"))
        checkpoint_id = integer(item["checkpoint_id"], "Initialization checkpoint_id", minimum=1)
        component_name = nonempty(item["component_name"], "Initialization component_name")
        if (component_name, checkpoint_id) in seen:
            raise invalid("Initialization inputs must be unique by component and checkpoint.")
        seen.add((component_name, checkpoint_id))
        result.append({"checkpoint_id": checkpoint_id, "component_name": component_name})
    return sorted(result, key=lambda item: (item["component_name"], item["checkpoint_id"]))


def _corpora(value):
    if value is _OMITTED:
        return []
    result = []
    seen = set()
    for item in _array(value, "external_corpora"):
        object_fields(item, "External corpus", required=("corpus_id", "path"))
        corpus_id = nonempty(item["corpus_id"], "External corpus corpus_id")
        if corpus_id in seen:
            raise invalid(f"External corpus {corpus_id!r} must have one declared path.")
        seen.add(corpus_id)
        result.append({
            "corpus_id": corpus_id,
            "path": nonempty(item["path"], "External corpus path"),
        })
    return sorted(result, key=lambda item: item["corpus_id"])


def _prediction(value):
    if value is None:
        return None, None
    fields = ("component_name", "version_id", "sample_id", "split")
    object_fields(value, "Prediction", required=(*fields, "content"))
    prediction = {key: nonempty(value[key], f"Prediction {key}") for key in fields}
    content = value["content"]
    prediction["digest"] = digest_bytes(content, "Prediction content")
    return prediction, content


def normalize_start(
    *,
    plan=None,
    components=None,
    origin_run_id=None,
    link_kind=None,
    link_checkpoint_id=None,
    initialization_inputs=_OMITTED,
    external_corpora=_OMITTED,
    evaluation_input=None,
    prediction=None,
    **unknown,
):
    """Build the source-independent request identity before checking its receipt."""
    if unknown:
        raise invalid(f"Start arguments contain unsupported fields {', '.join(sorted(unknown))!r}.")
    prediction, content = _prediction(prediction)
    values = {
        "plan": nonempty(plan, "Plan"),
        "components": _components(components),
        "origin_run_id": None if origin_run_id is None else integer(origin_run_id, "origin_run_id", minimum=1),
        "link_kind": None if link_kind is None else nonempty(link_kind, "link_kind"),
        "link_checkpoint_id": (
            None if link_checkpoint_id is None else integer(link_checkpoint_id, "link_checkpoint_id", minimum=1)
        ),
        "initialization_inputs": _initialization_inputs(initialization_inputs),
        "external_corpora": _corpora(external_corpora),
        "evaluation_input": None if evaluation_input is None else normalize_input(evaluation_input),
        "prediction": prediction,
    }
    return values, content


def accepted_evaluation_input(arguments):
    """Return the input chosen at acceptance, before stage fields are populated."""
    if arguments["prediction"] is not None:
        return normalize_input({
            "input_kind": "prediction",
            "input_version_id": arguments["prediction"]["version_id"],
        })
    return arguments["evaluation_input"]


def _validate_plan(arguments):
    plan = arguments["plan"]
    if plan not in _STAGES:
        raise invalid(f"Unknown plan {plan!r}.")
    components = arguments["components"]
    roles = [component["role"] for component in components]
    names = {component["name"] for component in components}
    for role in roles:
        if role not in _ROLES:
            raise invalid(f"Unknown component role {role!r}.")
    if len(names) != len(components):
        raise Error("invalid_config", "Component names must be unique.")
    if "train" in _STAGES[plan] and (roles.count("trainer") != 1 or "model" not in roles or "data" not in roles):
        raise Error("invalid_config", "A training plan requires one trainer and at least one model and data component.")
    if "evaluate" in _STAGES[plan] and "evaluator" not in roles:
        raise Error("invalid_config", "An evaluation plan requires an evaluator component.")
    if arguments["prediction"] is not None:
        name = arguments["prediction"]["component_name"]
        if not any(component["name"] == name and component["role"] == "data" for component in components):
            raise invalid(f"Prediction component {name!r} must name a data component.")
    initial = arguments["initialization_inputs"]
    if not names.issuperset(item["component_name"] for item in initial):
        raise invalid("Each initialization input must name a configured destination component.")

    origin = arguments["origin_run_id"]
    kind = arguments["link_kind"]
    checkpoint_id = arguments["link_checkpoint_id"]
    if kind not in (None, "continuation", "initialization"):
        raise invalid(f"Unknown checkpoint link kind {kind!r}.")
    if initial and kind != "initialization":
        raise invalid("initialization_inputs requires an initialization link.")
    if kind == "initialization" and (not initial or origin is not None or checkpoint_id is not None):
        raise invalid("An initialization requires initialization_inputs and omits origin_run_id and link_checkpoint_id.")
    if kind == "continuation" and (origin is None or checkpoint_id is None):
        raise invalid("A continuation requires origin_run_id and link_checkpoint_id.")
    if checkpoint_id is not None and kind != "continuation":
        raise invalid("link_checkpoint_id requires a continuation link.")
    if plan == "evaluate" and (origin is not None or kind is not None):
        raise invalid("An evaluation-only run cannot specify an origin or a checkpoint link.")
    prediction = arguments["prediction"]
    evaluation = arguments["evaluation_input"]
    if plan == "evaluate":
        if (prediction is None) == (evaluation is None):
            raise invalid("An evaluation-only run requires exactly one of evaluation_input and prediction.")
    elif prediction is not None or evaluation is not None:
        raise invalid("A training run cannot specify evaluation_input or prediction at start.")


def _check_continuation(db, checkpoint_id, reconcile):
    from .administration import continuation_holder

    holder = continuation_holder(db, checkpoint_id)
    if holder is not None:
        raise Error("continuation_busy",
                    f"Checkpoint {checkpoint_id} has a continuation reservation held by run {holder['run_id']}.")
    rows = db.execute(
        "SELECT id, state, link_kind FROM runs WHERE link_checkpoint_id = ? ORDER BY id",
        (checkpoint_id,),
    ).fetchall()
    for run in rows:
        if run["state"] in TERMINAL:
            continue
        if run["state"] not in ACTIVE or run["link_kind"] != "continuation":
            raise invalid(f"Cannot classify continuation occupancy for run {run['id']}.")
        if reconcile(db, run["id"]) not in TERMINAL:
            raise Error("continuation_busy", f"Checkpoint {checkpoint_id} is in use by continuation run {run['id']}.")


def _resolve_origin(database, db, arguments, observed_blobs, reconcile):
    origin = arguments["origin_run_id"]
    kind = arguments["link_kind"]
    if origin is not None:
        origin_row = db.execute("SELECT state FROM runs WHERE id = ?", (origin,)).fetchone()
        if origin_row is None:
            raise Error("not_found", f"Origin run {origin} does not exist.")
        if kind == "continuation":
            checkpoint_id = arguments["link_checkpoint_id"]
            _check_continuation(db, checkpoint_id, reconcile)
            require_checkpoint(database, db, checkpoint_id, run_id=origin, observed_blobs=observed_blobs)
        elif origin_row["state"] not in ("failed", "interrupted"):
            raise invalid(f"Origin run {origin} must be failed or interrupted for a restart without a checkpoint.")

    checkpoints = {item["checkpoint_id"] for item in arguments["initialization_inputs"]}
    for checkpoint_id in sorted(checkpoints):
        require_checkpoint(database, db, checkpoint_id, observed_blobs=observed_blobs)
    return origin


@dataclass(frozen=True)
class _PreparedStart:
    source: PreparedBlob
    prediction: PreparedBlob | None
    external_links: dict[str, str]


def observe_start_inputs(database, arguments, prepared):
    """Read the current input digests, then verify their bytes outside the transaction."""
    checkpoints = {item["checkpoint_id"] for item in arguments["initialization_inputs"]}
    if arguments["link_checkpoint_id"] is not None:
        checkpoints.add(arguments["link_checkpoint_id"])
    named_output = None
    evaluation = arguments["evaluation_input"]
    if evaluation is not None and evaluation["input_kind"] == "checkpoint":
        checkpoints.add(evaluation["input_checkpoint_id"])
    if evaluation is not None and evaluation["input_kind"] == "evaluation_blob":
        named_output = (evaluation["input_blob_evaluation_id"], evaluation["input_blob_name"])
    digests = {prepared.source.digest}
    if prepared.prediction is not None:
        digests.add(prepared.prediction.digest)
    if checkpoints or named_output is not None:
        try:
            with database.observe(recover=True) as db:
                for checkpoint_id in checkpoints:
                    row = db.execute("SELECT state_digest FROM checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
                    if row is not None and row["state_digest"] is not None:
                        digests.add(row["state_digest"])
                if named_output is not None:
                    row = db.execute(
                        "SELECT digest FROM evaluation_blobs WHERE evaluation_id = ? AND name = ?", named_output,
                    ).fetchone()
                    if row is not None:
                        digests.add(row["digest"])
        except Error as error:
            if error.code != "not_found":
                raise
    return {digest: database.observe_blob(digest) for digest in sorted(digests)}


def _import_prediction(database, db, run_id, prediction, prepared, observed_blobs, source_digest):
    version_id = prediction["version_id"]
    digest = prepared.digest
    payload = {
        "version_id": version_id,
        "kind": "bytes",
        "version_inputs": [],
        "samples": [{
            "version_id": version_id,
            "sample_id": prediction["sample_id"],
            "split": prediction["split"],
            "digest": digest,
            "sample_inputs": [],
        }],
    }

    def publish():
        if digest != source_digest:
            database.publish_prepared_blob(db, prepared, observed_blobs)

    register_prepared_version(db, run_id, prediction["component_name"], payload, publish, verify_reused=publish)


@contextmanager
def prepare_start(database, arguments, prediction_content, project_root):
    """Resolve links, verify frozen components, and stage bytes for admission."""
    _validate_plan(arguments)
    try:
        project = (Path.cwd() if project_root is None else Path(project_root)).resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise Error("invalid_config", f"Cannot resolve the project root ({error}).") from error
    if not project.is_dir():
        raise Error("invalid_config", "The project root must be a directory.")
    links = resolve_external_corpora(project, arguments["external_corpora"])
    archive = capture_source(project, database.root, external_targets=links.values())
    verify_components(
        archive, arguments["components"], links, work_dir=store_work_directory(database.root),
    )
    with ExitStack() as stack:
        source = stack.enter_context(database.prepare_blob(archive))
        prediction = None
        if prediction_content is not None:
            prediction = stack.enter_context(database.prepare_blob(prediction_content))
        yield _PreparedStart(source, prediction, links)


def accept_start(database, db, *, request_id, arguments, prepared, observed_blobs, reconcile):
    """Validate live references and record the run in its acceptance transaction."""
    origin = _resolve_origin(database, db, arguments, observed_blobs, reconcile)
    evaluation_input = arguments["evaluation_input"]
    if evaluation_input is not None:
        validate_input(database, db, evaluation_input, observed_blobs=observed_blobs)
    source_digest = database.publish_prepared_blob(db, prepared.source, observed_blobs)
    plan = arguments["plan"]
    launch_id = uuid4().hex
    run_id = allocate_ids(db, "runs")
    db.execute(
        """INSERT INTO runs (id, plan, state, accepted_at, origin_run_id, link_kind, link_checkpoint_id,
                            source_digest, launch_id, start_request_id)
           VALUES (?, ?, 'accepted', ?, ?, ?, ?, ?, ?, ?)""",
        (
            run_id, plan, now(), origin, arguments["link_kind"],
            arguments["link_checkpoint_id"], source_digest, launch_id, request_id,
        ),
    )
    db.executemany(
        "INSERT INTO stages (run_id, kind, state) VALUES (?, ?, ?)",
        ((run_id, kind, "pending") for kind in _STAGES[plan]),
    )
    db.executemany(
        "INSERT INTO components (run_id, name, role, class_name, settings) VALUES (?, ?, ?, ?, ?)",
        (
            (run_id, component["name"], component["role"], component["class_name"], json_text(component["settings"]))
            for component in arguments["components"]
        ),
    )
    db.executemany(
        "INSERT INTO initialization_inputs (run_id, component_name, checkpoint_id) VALUES (?, ?, ?)",
        ((run_id, item["component_name"], item["checkpoint_id"]) for item in arguments["initialization_inputs"]),
    )
    if prepared.prediction is not None:
        _import_prediction(database, db, run_id, arguments["prediction"], prepared.prediction,
                           observed_blobs, source_digest)
    return run_id, launch_id
