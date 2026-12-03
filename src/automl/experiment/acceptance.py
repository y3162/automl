"""Normalize and accept starts while the caller holds the store's write transaction."""

from pathlib import Path

from automl.paths import store_work_directory

from .facts import register_version
from .lifecycle import now, reconcile_run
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


def _corpora(value):
    if value is _OMITTED:
        return []
    result = []
    for item in _array(value, "external_corpora"):
        object_fields(item, "External corpus", required=("corpus_id", "path"))
        result.append({
            "corpus_id": nonempty(item["corpus_id"], "External corpus corpus_id"),
            "path": nonempty(item["path"], "External corpus path"),
        })
    return sorted(result, key=lambda item: (item["corpus_id"], item["path"]))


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
    initial_components=_OMITTED,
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
        "initial_components": sorted(
            nonempty(name, "Initial component name")
            for name in ([] if initial_components is _OMITTED else _array(initial_components, "initial_components"))
        ),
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
    initial = arguments["initial_components"]
    if len(set(initial)) != len(initial):
        raise invalid("Initial component names must be unique.")
    if not names.issuperset(initial):
        raise invalid("Each initial component name must name a configured component.")


def _check_continuation(database, db, checkpoint_id):
    rows = db.execute(
        "SELECT id, state, link_kind FROM runs WHERE link_checkpoint_id = ? ORDER BY id",
        (checkpoint_id,),
    ).fetchall()
    for run in rows:
        if run["state"] in TERMINAL or run["link_kind"] == "initialization":
            continue
        if run["state"] not in ACTIVE or run["link_kind"] != "continuation":
            raise invalid(f"Cannot classify continuation occupancy for run {run['id']}.")
        if reconcile_run(database, db, run["id"]) not in TERMINAL:
            raise Error("continuation_busy", f"Checkpoint {checkpoint_id} is in use by continuation run {run['id']}.")


def _resolve_origin(database, db, arguments):
    origin = arguments["origin_run_id"]
    link_kind = arguments["link_kind"]
    checkpoint_id = arguments["link_checkpoint_id"]
    initial = arguments["initial_components"]
    if link_kind not in (None, "continuation", "initialization"):
        raise invalid(f"Unknown checkpoint link kind {link_kind!r}.")
    if (link_kind is None) != (checkpoint_id is None):
        raise invalid("link_kind and link_checkpoint_id must be supplied together.")
    if initial and link_kind != "initialization":
        raise invalid("initial_components requires an initialization link.")
    if arguments["plan"] == "evaluate":
        if origin is not None or link_kind is not None:
            raise invalid("An evaluation-only run cannot specify an origin or a checkpoint link.")
        return None
    origin_row = None
    if origin is not None:
        origin_row = db.execute("SELECT state FROM runs WHERE id = ?", (origin,)).fetchone()
        if origin_row is None:
            raise Error("not_found", f"Origin run {origin} does not exist.")
    if link_kind is not None:
        if link_kind == "continuation":
            if origin is None:
                raise invalid("A continuation requires the run that created its checkpoint as origin_run_id.")
            _check_continuation(database, db, checkpoint_id)
        checkpoint = require_checkpoint(database, db, checkpoint_id, run_id=origin)
        return checkpoint["run_id"]
    if origin_row is not None and origin_row["state"] not in ("failed", "interrupted"):
        raise invalid(f"Origin run {origin} must be failed or interrupted for a restart without a checkpoint.")
    return origin


def _resolve_input(database, db, arguments):
    prediction = arguments["prediction"]
    evaluation = arguments["evaluation_input"]
    if arguments["plan"] == "evaluate":
        if (prediction is None) == (evaluation is None):
            raise invalid("An evaluation-only run requires exactly one of evaluation_input and prediction.")
        if evaluation is not None:
            validate_input(database, db, evaluation)
    elif prediction is not None or evaluation is not None:
        raise invalid("A training run cannot specify evaluation_input or prediction at start.")


def _import_prediction(database, db, run_id, prediction, content):
    register_version(database, db, run_id, prediction["component_name"], {
        "version_id": prediction["version_id"],
        "kind": "bytes",
        "version_inputs": [],
        "samples": [{
            "sample_id": prediction["sample_id"],
            "split": prediction["split"],
            "content": content,
            "sample_inputs": [],
        }],
    })


def accept_start(database, db, *, arguments, prediction_content, project_root):
    """Write a validated run and return its ID and resolved writer links."""
    _validate_plan(arguments)
    origin = _resolve_origin(database, db, arguments)
    _resolve_input(database, db, arguments)
    try:
        project = (Path.cwd() if project_root is None else Path(project_root)).resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise Error("invalid_config", f"Cannot resolve the project root ({error}).") from error
    if not project.is_dir():
        raise Error("invalid_config", "The project root must be a directory.")
    links = resolve_external_corpora(project, arguments["external_corpora"])
    archive = capture_source(
        project, database.root, external_targets=links.values(), staging_directory=db.blob_directory.parent,
    )
    verify_components(
        archive, arguments["components"], links, work_dir=store_work_directory(database.root),
    )
    source_digest = database.put_blob(db, archive)
    plan = arguments["plan"]
    run_id = db.execute(
        """INSERT INTO runs (plan, state, accepted_at, origin_run_id, link_kind, link_checkpoint_id, source_digest)
           VALUES (?, 'accepted', ?, ?, ?, ?, ?)""",
        (
            plan, now(), origin, arguments["link_kind"],
            arguments["link_checkpoint_id"], source_digest,
        ),
    ).lastrowid
    db.executemany(
        "INSERT INTO stages (run_id, kind, state) VALUES (?, ?, 'pending')",
        ((run_id, kind) for kind in _STAGES[plan]),
    )
    db.executemany(
        "INSERT INTO components (run_id, name, role, class_name, settings) VALUES (?, ?, ?, ?, ?)",
        (
            (run_id, component["name"], component["role"], component["class_name"], json_text(component["settings"]))
            for component in arguments["components"]
        ),
    )
    db.executemany(
        "INSERT INTO initial_components (run_id, component_name) VALUES (?, ?)",
        ((run_id, name) for name in arguments["initial_components"]),
    )
    if arguments["prediction"] is not None:
        _import_prediction(database, db, run_id, arguments["prediction"], prediction_content)
    return run_id, links
