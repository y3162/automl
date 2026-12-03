"""Components copied into a temporary checkout for execution by the real writer."""

import atexit
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

from automl import runtime
from automl.experiment import Error


CONTROL = Path("data/control")
VERSION_ID = "recipe/1"
SAMPLES = [
    {"sample_id": "beta", "split": "test", "sample_inputs": []},
    {"sample_id": "alpha", "split": "train", "sample_inputs": []},
]


def rendezvous(name, *, on_stop=None):
    """Signal arrival via the declared control directory and wait for the test."""
    stamp = CONTROL / f"{name}.entered"
    writing = stamp.with_suffix(".writing")
    writing.write_text(json.dumps({"pid": os.getpid(), "ppid": os.getppid(), "cwd": str(Path.cwd())}))
    writing.replace(stamp)
    deadline = time.monotonic() + 45
    while not (CONTROL / f"{name}.release").is_file():
        if on_stop is not None and runtime.stop_requested():
            on_stop()
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Test did not release {name}.")
        time.sleep(.012)


def _interrupt():
    runtime.record_log("after_stop", b"flushed before interruption")
    raise runtime.Interrupted()


class Component:
    def __init__(self, settings):
        self.settings = settings
        if "construction_trace" in settings:
            path = CONTROL / settings["construction_trace"]
            with path.open("a", encoding="utf-8") as stream:
                stream.write(settings["label"] + "\n")
        if "construct_gate" in settings:
            rendezvous(settings["construct_gate"])
        if settings.get("crash_in_constructor"):
            raise ValueError("constructor failed")
        if settings.get("exit_in_constructor"):
            os._exit(0)


class Trainer(Component):
    def run(self, components):
        settings = self.settings
        assert self is components["trainer"]
        link = runtime.link()
        if link is not None:
            runtime.record_log("link", json.dumps(link).encode())
            source = runtime.read("checkpoint", checkpoint_id=link["link_checkpoint_id"])
            runtime.record_log("linked_state", source.blobs[source.payload["state_digest"]])

        if settings.get("inspect_source"):
            packages = {}
            for dist in importlib.metadata.distributions():
                name = dist.metadata.get("Name")
                if name and dist.version:
                    packages.setdefault(name, dist.version)
            observations = {
                "captured": Path("src/frozen.txt").read_text(),
                "external": (CONTROL / "sample.txt").read_text(),
                "module_from_snapshot": Path(__file__).resolve().is_relative_to(Path.cwd() / "src"),
                "environment_present": Path(".env").exists(),
                "python_implementation": platform.python_implementation(),
                "python_version": platform.python_version(),
                "packages": packages,
            }
            runtime.record_log("observations", json.dumps(observations).encode())

        version = {
            "version_id": VERSION_ID,
            "kind": "recipe",
            "recipe": {"rule": "fixed-labeled-samples", "seed": 11},
            "criteria": None,
            "version_inputs": [],
            "samples": SAMPLES,
        }
        assert runtime.register_version("data", version) == VERSION_ID
        runtime.record_usage(2, 1, VERSION_ID, "alpha", {"scale": 1.0})
        runtime.record_usage(0, 1, VERSION_ID, "beta")
        extents = [{"process": 2, "end_position": 1}, {"process": 0, "end_position": 1}]
        state = settings.get("state", "checkpoint state").encode()
        checkpoint_id = runtime.record_checkpoint(1, {"step": 3}, state, extents)
        runtime.record_usage(0, 2, VERSION_ID, "alpha", {"beyond_checkpoint": True})
        print("training checkpoint recorded", flush=True)
        print("trainer diagnostic", file=sys.stderr, flush=True)

        if settings.get("verify"):
            try:
                runtime.evaluation_input()
            except Error as error:
                assert error.code == "invalid_request"
            else:
                raise AssertionError("Training cannot read the evaluation stage input")
            evaluation = runtime.record_evaluation(1, checkpoint_id=checkpoint_id)
            runtime.record_measurement(evaluation, VERSION_ID, "alpha", {"value": 1.0})
            runtime.record_evaluation_blob(evaluation, "verification", b"validation snapshot")

        if "gate" in settings:
            on_stop = _interrupt if settings.get("cooperative") else None
            rendezvous(settings["gate"], on_stop=on_stop)
        if settings.get("replay_checkpoint"):
            assert runtime.record_checkpoint(1, {"step": 3}, state, list(reversed(extents))) == checkpoint_id
        if settings.get("exit_in_train"):
            os._exit(0)
        if settings.get("fail_in_train"):
            raise ValueError("trainer failed")
        if settings.get("exit_after_train"):
            atexit.register(os._exit, 9)
        if "exit_gate" in settings:
            atexit.register(rendezvous, settings["exit_gate"])
        if "reply" in settings:
            return settings["reply"]
        if "select" in settings:
            return {"checkpoint_id": checkpoint_id, "evaluators": settings["select"]}
        return None


class Evaluator(Component):
    def evaluate(self, components):
        settings = self.settings
        label = settings["label"]
        assert self is components[label]
        inputs = runtime.evaluation_input()
        if "trace" in settings:
            with (CONTROL / settings["trace"]).open("a", encoding="utf-8") as stream:
                stream.write(label + "\n")
        runtime.record_log(f"input/{label}", json.dumps(inputs, sort_keys=True).encode())
        if "gate" in settings:
            on_stop = _interrupt if settings.get("cooperative") else None
            rendezvous(settings["gate"], on_stop=on_stop)
        if settings.get("fail_in_eval"):
            raise ValueError("evaluator failed")
        if not settings.get("measure"):
            return

        kind = inputs["input_kind"]
        if kind == "checkpoint":
            checkpoint = runtime.read("checkpoint", checkpoint_id=inputs["input_checkpoint_id"])
            supplied = checkpoint.blobs[checkpoint.payload["state_digest"]]
            version_id, sample_id = VERSION_ID, "beta"
        elif kind == "prediction":
            version_id, sample_id = inputs["input_version_id"], settings["prediction_sample"]
            sample = runtime.read("sample", version_id=version_id, sample_id=sample_id)
            supplied = sample.blobs[sample.payload["digest"]]
        else:
            version_id, sample_id = inputs["input_measurement_version_id"], inputs["input_measurement_sample_id"]
            original = runtime.read("measurement", evaluation_id=inputs["input_measurement_evaluation_id"],
                                    version_id=version_id, sample_id=sample_id)
            supplied = json.dumps(original.payload["value"]).encode()
        evaluation = runtime.record_evaluation(1)
        runtime.record_measurement(evaluation, version_id, sample_id, {"size": len(supplied)})
        runtime.record_aggregate(evaluation, 1, len(supplied),
                                 [{"version_id": version_id, "sample_id": sample_id}])
        runtime.record_evaluation_blob(evaluation, f"echo/{label}", supplied)
