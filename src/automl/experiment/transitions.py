"""Apply run-child stage transitions in the writer's transaction."""

from .facts import record_log
from .measurement import (
    INPUT_FIELDS,
    checkpoint_input,
    normalize_input,
    require_checkpoint,
    running_stage,
    validate_input,
)
from .values import Error, digest_text, integer, invalid, json_text, nonempty, object_fields, stored_json


def require_active_stage(db, run_id):
    return running_stage(db, run_id)["kind"]


def _run(db, run_id):
    run = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if run is None:
        raise Error("not_found", f"Run {run_id} does not exist.")
    return run


def _link(db, run_id, run):
    kind = run["link_kind"]
    if kind is None:
        return None
    if kind == "continuation":
        return {"link_kind": kind, "link_checkpoint_id": run["link_checkpoint_id"]}
    if kind == "initialization":
        inputs = db.execute(
            """SELECT checkpoint_id, component_name FROM initialization_inputs WHERE run_id = ?
               ORDER BY component_name, checkpoint_id""",
            (run_id,),
        )
        return {"link_kind": kind, "initialization_inputs": [dict(item) for item in inputs]}
    raise invalid(f"Run {run_id} has an unsupported link kind {kind!r}.")


def _initialize(db, run_id, run, python_implementation, python_version, packages, execution_environment):
    if run["python_implementation"] is not None or run["python_version"] is not None:
        raise invalid(f"Run {run_id} already has interpreter metadata.")
    nonempty(python_implementation, "python_implementation")
    nonempty(python_version, "python_version")
    if not isinstance(packages, dict):
        raise invalid("Package versions must be an object.")
    object_fields(execution_environment, "Execution environment", required=("common", "python", "machine"))
    nonempty(execution_environment["machine"], "Environment machine architecture")
    common = object_fields(execution_environment["common"], "Common code", required=("path", "sha256"))
    python = object_fields(execution_environment["python"], "Python executable",
                           required=("path", "sha256", "cache_tag", "optimization"))
    for item in (common, python):
        nonempty(item["path"], "Execution environment path")
        digest_text(item["sha256"], "Execution environment digest")
    nonempty(python["cache_tag"], "Python ABI tag")
    integer(python["optimization"], "Python optimization level", minimum=0)
    components = []
    for row in db.execute(
        "SELECT name, role, class_name, settings FROM components WHERE run_id = ? ORDER BY name",
        (run_id,),
    ):
        components.append({**dict(row), "settings": stored_json(row["settings"], "component settings")})
    db.executemany(
        "INSERT INTO packages (run_id, distribution, version) VALUES (?, ?, ?)",
        ((run_id, nonempty(name, "Distribution name"), nonempty(version, "Distribution version"))
         for name, version in packages.items()),
    )
    db.execute(
        """UPDATE runs SET python_implementation = ?, python_version = ?, execution_environment = ?
           WHERE id = ?""",
        (python_implementation, python_version, json_text(execution_environment), run_id),
    )
    return {"plan": run["plan"], "components": components}


def _observe_environment(db, run_id, run, files):
    if run["execution_environment"] is None:
        raise invalid("The run's execution environment has not been initialized.")
    if not isinstance(files, list) or not files:
        raise invalid("An environment observation requires one or more files.")
    for file in files:
        object_fields(file, "Observed execution file", required=("path", "sha256", "modules", "mapped"))
        nonempty(file["path"], "Observed execution file path")
        if file["sha256"] is not None:
            digest_text(file["sha256"], "Observed execution file digest")
        if not isinstance(file["modules"], list):
            raise invalid("Observed module names must be an array.")
        for module in file["modules"]:
            nonempty(module, "Observed module name")
        if not isinstance(file["mapped"], bool):
            raise invalid("The mapped field of an observed file must be boolean.")
    db.execute(
        """INSERT INTO environment_observations (run_id, ordinal, files)
           SELECT ?, COALESCE(MAX(ordinal), 0) + 1, ? FROM environment_observations WHERE run_id = ?""",
        (run_id, json_text(files), run_id),
    )


def _change_stage(db, run_id, kind, before, after, *, reason=None):
    updated = db.execute(
        """UPDATE stages SET state = ?, reason = COALESCE(reason, ?)
           WHERE run_id = ? AND kind = ? AND state = ?""",
        (after, reason, run_id, kind, before),
    )
    if updated.rowcount != 1:
        raise invalid(f"Run {run_id} requires the {kind} stage to be {before}.")


def _evaluators(db, run_id):
    return [
        row["name"] for row in db.execute(
            "SELECT name FROM components WHERE run_id = ? AND role = 'evaluator' ORDER BY name",
            (run_id,),
        )
    ]


def _start_evaluation(database, db, run_id, inputs, evaluators):
    updated = db.execute(
        f"""UPDATE stages SET state = 'running', {', '.join(f'{field} = ?' for field in INPUT_FIELDS)}
            WHERE run_id = ? AND kind = 'evaluate' AND state = 'pending'""",
        (*(inputs[field] for field in INPUT_FIELDS), run_id),
    )
    if updated.rowcount != 1:
        raise invalid(f"Run {run_id} requires a pending evaluation stage.")
    record_log(database, db, run_id, "evaluators", json_text(evaluators).encode("utf-8"), reserved=True)
    return evaluators


def _begin(database, db, run_id, plan, accepted_input, observed_blobs):
    if plan == "evaluate":
        inputs = normalize_input(accepted_input)
        validate_input(database, db, inputs, observed_blobs=observed_blobs)
        return _start_evaluation(database, db, run_id, inputs, _evaluators(db, run_id))
    _change_stage(db, run_id, "train", "pending", "running")
    return None


def _finish_train(database, db, run_id, plan, result, *, observed_blobs):
    if plan == "train":
        if result is not None:
            raise invalid("A train procedure must return None after successful training.")
        _change_stage(db, run_id, "train", "running", "succeeded")
        return None
    if plan != "train_then_evaluate":
        raise invalid(f"Run {run_id} must include training before evaluation.")

    result = object_fields(result, "Trainer result", optional=("checkpoint_id", "evaluators", "failed", "skipped"))
    if result.keys() == {"checkpoint_id", "evaluators"}:
        inputs = checkpoint_input(result["checkpoint_id"])
        require_checkpoint(database, db, result["checkpoint_id"], run_id=run_id, observed_blobs=observed_blobs)
        names = result["evaluators"]
        available = set(_evaluators(db, run_id))
        if not isinstance(names, list) or any(not isinstance(name, str) or name not in available for name in names):
            raise invalid("Trainer evaluators must be an array of configured evaluator names.")
        if len(names) != len(set(names)):
            raise invalid("Trainer evaluator names must be unique.")
        _change_stage(db, run_id, "train", "running", "succeeded")
        return _start_evaluation(database, db, run_id, inputs, names)

    if result.keys() == {"skipped"} or result.keys() == {"failed"}:
        kind = next(iter(result))
        reason = json_text(result[kind])
        _change_stage(db, run_id, "train", "running", "succeeded")
        _change_stage(db, run_id, "evaluate", "pending", kind, reason=reason)
        return None
    raise invalid("Trainer result must select a checkpoint and evaluators or specify skipped or failed with a reason.")


def _fail_stage(db, run_id, plan, kind, reason):
    if kind not in ("train", "evaluate") or require_active_stage(db, run_id) != kind:
        raise invalid(f"Run {run_id} requires a running training or evaluation stage to report failure.")
    if not isinstance(reason, str):
        raise invalid("A procedure exception must have a string message.")
    _change_stage(db, run_id, kind, "running", "failed", reason=json_text(reason))
    if kind == "train" and plan == "train_then_evaluate":
        _change_stage(db, run_id, "evaluate", "pending", "skipped")


def handle_transition(database, db, run_id, operation, kwargs, accepted_input, *, observed_blobs=None):
    """Handle an internal child verb and return its result for the RPC response."""
    if operation == "evaluation_input":
        stage = running_stage(db, run_id)
        if stage["kind"] != "evaluate":
            raise invalid("evaluation_input is available during the evaluation stage.")
        return {field: stage[field] for field in INPUT_FIELDS}

    run = _run(db, run_id)
    if operation == "link":
        return _link(db, run_id, run)
    if run["state"] != "running":
        raise invalid(f"Run {run_id} must be running to change stages or record interpreter metadata.")
    plan = run["plan"]
    if plan not in ("train", "evaluate", "train_then_evaluate"):
        raise invalid(f"Run {run_id} has an unsupported plan {ascii(plan)}.")

    if operation == "initialize":
        return _initialize(db, run_id, run, **kwargs)
    if operation == "observe_environment":
        return _observe_environment(db, run_id, run, **kwargs)
    if operation == "begin":
        return _begin(database, db, run_id, plan, accepted_input, observed_blobs)
    if operation == "finish_train":
        return _finish_train(database, db, run_id, plan, **kwargs, observed_blobs=observed_blobs)
    if operation == "finish_evaluation":
        _change_stage(db, run_id, "evaluate", "running", "succeeded")
        return None
    if operation == "fail_stage":
        return _fail_stage(db, run_id, plan, **kwargs)
    raise invalid("The child requested an unsupported transition.")
