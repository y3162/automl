"""Subprocess entry point for validating components from a specific code revision."""
import base64
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from automl.dataset import Dataset
from automl.model import Model
from automl.trainer import Trainer

from automl.experiment.config import Components, load_implementation, resolve_config
from automl.experiment.errors import ExperimentError
from automl.experiment.replay import _environment


def _validate(request):
    source = Path(request["source"])
    resolved = resolve_config(request["raw"], source)
    components = Components(resolved, source)
    if request.get("evaluation_input") == "measurements":
        evaluator = load_implementation(components.specs["evaluator"]["implementation"])
        if not evaluator.uses_saved_measurements:
            raise ExperimentError("invalid_request", "evaluation requires a checkpoint or predictions",
                                  component="evaluator")
    resume = request.get("resume")
    if resume is not None:
        trainer = components.create("trainer", Trainer)
        if not trainer.supports_resume:
            raise ExperimentError("invalid_request", f"cannot resume trainer: {type(trainer).__name__} does not support resuming training",
                                  component="trainer")
    restored_models = {}
    if "states" in request:
        from automl.experiment.state import decode_states

        states = decode_states(base64.b64decode(request["states"], validate=True))
        for name, state in states["models"].items():
            try:
                restored_models[name] = components.create(name, Model, mode="restore", state=state)
            except (ValueError, KeyError, TypeError) as exc:
                raise ExperimentError("invalid_config", f"cannot restore model {name!r}: {exc}", component=name, restore_error=True) from exc
    if resume is not None:
        training = resume["training"]
        if isinstance(training, str):
            training = base64.b64decode(training, validate=True)
        try:
            validate_checkpoint = getattr(trainer, "validate_restored_checkpoint", None)
            if validate_checkpoint is None:
                trainer.validate_resume(training, resume["progress"])
            else:
                validate_checkpoint(restored_models, training, resume["progress"])
            validate_transforms = getattr(trainer, "validate_transform_resume", None)
            if validate_transforms is not None:
                validate_transforms(components, training)
        except (ValueError, KeyError, TypeError) as exc:
            raise ExperimentError("invalid_request", f"cannot resume trainer: {exc}", component="trainer", restore_error=True) from exc

    inputs = []
    dependencies = set(request.get("required_dependencies", ()))
    for name, spec in components.specs.items():
        cls = load_implementation(spec["implementation"])
        if name != "trainer" or "train" in resolved["plan"]:
            dependencies.update(cls.dependencies(name, components.specs, resolved["plan"]))
        if issubclass(cls, Dataset):
            try:
                for digest, path in cls.replay_files(spec["settings"], source).items():
                    inputs.append({"component": name, "sha256": digest, "path": str((source / path).resolve())})
            except Exception as exc:
                raise ExperimentError("invalid_config", f"cannot locate inputs for {name}: {exc}", component=name) from exc
    environment = _environment(dependencies)
    if missing := [name for name, version in environment.items() if version is None]:
        raise ExperimentError("invalid_config", "Missing required dependencies", dependencies=missing)
    return {"config": resolved, "inputs": inputs, "environment": environment}


def main():
    try:
        with redirect_stdout(sys.stderr):
            response = _validate(json.load(sys.stdin))
        print(json.dumps(response, allow_nan=False))
    except Exception as exc:
        error = exc.as_dict() if isinstance(exc, ExperimentError) else {"message": str(exc), "details": {}}
        print(json.dumps({"error": error}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
