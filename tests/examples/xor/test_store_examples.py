"""Exercise the shipped XOR configurations through Store and the frozen child."""

import json
import math
import shutil
import time
from copy import deepcopy
from decimal import Decimal, localcontext
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest

from automl.dataset.catalog import json_bytes
from automl.experiment import Store, load_start_config
from automl.experiment.manager import shutdown
from automl.experiment.state import decode_states
from automl.paths import store_work_directory
from examples.xor.components.model import ProductLogistic, TinyMLP


PROJECT = Path(__file__).resolve().parents[3]
CONFIGS = PROJECT / "configs/examples/xor"


@pytest.fixture
def store_project():
    mock = PROJECT / "data/mock"
    stores = mock / "store"
    stores.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stores, prefix="xor-store-") as owned:
        root = Path(owned)
        work = mock / "work" / root.name
        project = work / "project"
        examples = project / "src/examples"
        shutil.copytree(PROJECT / "src/examples/xor", examples / "xor",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(PROJECT / "src/examples/__init__.py", examples / "__init__.py")
        store_root = root / "original"
        try:
            yield Store(store_root), project
        finally:
            shutdown(store_root)
            shutil.rmtree(store_work_directory(store_root), ignore_errors=True)
            shutil.rmtree(work)


def _config(filename="inline.yaml"):
    return load_start_config(CONFIGS / filename)


def _component(config, name):
    return next(component for component in config["components"] if component["name"] == name)


def _start(store, project, config, **fields):
    return store.start(request_id=uuid4().hex, project_root=project, **config, **fields).payload["run_id"]


def _wait(store, run_id, expected="succeeded", *, timeout=45):
    state = store.wait(request_id=uuid4().hex, run_id=run_id, timeout=timeout).payload
    assert state["state"] == expected, (state, _read(store, "logs", run_id=run_id))
    return state


def _read(store, record, **keys):
    return store.read(request_id=uuid4().hex, record=record, **keys).payload


def _checkpoint(store, checkpoint_id):
    point = store.read(request_id=uuid4().hex, record="checkpoint", checkpoint_id=checkpoint_id)
    return point.payload, decode_states(point.blobs[point.payload["state_digest"]])


def _last_point(store, run_id):
    return max(_read(store, "checkpoints", run_id=run_id)["checkpoints"], key=lambda point: point["ordinal"])


def _assert_extent(point, end_position):
    assert point["checkpoint_extents"] == [{
        "checkpoint_id": point["checkpoint_id"], "process": 0, "end_position": end_position,
    }]


def _evaluation(store, run_id, ordinal=-1):
    row, = (row for row in _read(store, "evaluations", run_id=run_id)["evaluations"] if row["ordinal"] == ordinal)
    return _read(store, "evaluation", evaluation_id=row["evaluation_id"])


def _eval_config(config):
    return {
        "plan": "evaluate",
        "components": [
            deepcopy(component) for component in config["components"]
            if component["name"] not in {"trainer", "validation"}
        ],
    }


def _train_config(config):
    config["plan"] = "train"
    _component(config, "trainer")["settings"].pop("final_evaluators", None)
    return config


def test_saturated_xor_label_keeps_its_finite_gradient(store_project):
    store, project = store_project
    config = _train_config(_config())
    coordinate, bias, rate = 1e10, 40.0, 0.4
    _component(config, "dataset")["settings"]["splits"]["train"] = [[coordinate, coordinate, 1]]
    _component(config, "model")["settings"] = {"weight": 0.0, "bias": bias}
    _component(config, "trainer")["settings"].update(rounds=1, save_every=1, rate=rate)

    run = _start(store, project, config)
    _wait(store, run)
    point, state = _checkpoint(store, _last_point(store, run)["checkpoint_id"])
    _assert_extent(point, 1)
    actual = [state["models"]["model"]["weight"], point["progress"]["loss"]]
    expected = [rate * coordinate ** 2 / (1 + math.exp(bias)), math.log1p(math.exp(-bias))]
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-12)


def test_inline_xor_records_the_recipe_usage_and_saved_evaluation(store_project):
    store, project = store_project
    config = _config()
    run_id = _start(store, project, config)
    _wait(store, run_id)
    points = _read(store, "checkpoints", run_id=run_id)["checkpoints"]
    assert [point["ordinal"] for point in points] == [4, 8, 12]
    usages = _read(store, "usages", run_id=run_id)["usages"]
    assert [usage["position"] for usage in usages] == list(range(1, 49))
    assert all(usage["process"] == 0 for usage in usages)
    assert {usage["sample_id"] for usage in usages} == {f"train/{index}" for index in range(4)}
    assert usages[0]["conditions"] == {
        "round": 1, "batch": 1, "batch_index": 0,
        "transform": {"component_name": "transform", "conditions": {}},
    }

    version_id, = {usage["version_id"] for usage in usages}
    version = _read(store, "version", version_id=version_id)
    assert (version["kind"], version["version_inputs"]) == ("recipe", [])
    splits = _component(config, "dataset")["settings"]["splits"]
    assert version["recipe"]["splits"] == splits
    assert version["criteria"]["sha256"] == sha256(json_bytes(splits)).hexdigest()
    assert len(version["samples"]) == 12
    assert all(sample["digest"] is None and sample["sample_inputs"] == [] for sample in version["samples"])

    for point in points:
        checkpoint_id = point["checkpoint_id"]
        saved, state = _checkpoint(store, checkpoint_id)
        _assert_extent(saved, point["ordinal"] * 4)
        assert state["training"]["rounds"] == point["ordinal"]
        validation = _evaluation(store, run_id, point["ordinal"])
        assert validation["input_checkpoint_id"] == checkpoint_id
        assert validation["aggregates"][0]["value"]["split"] == "validation"
        assert {row["sample_id"] for row in validation["measurements"]} == {
            f"validation/{index}" for index in range(4)
        }
        assert all(row["value"]["transform_stages"] == [{"component_name": "transform", "conditions": {}}]
                   for row in validation["measurements"])

    evaluation = _evaluation(store, run_id)
    assert evaluation["input_checkpoint_id"] == points[-1]["checkpoint_id"]
    summary = evaluation["aggregates"][0]["value"]
    assert (summary["error_rate"], summary["count"], summary["split"]) == (0.0, 4, "test")
    assert [row["sample_id"] for row in evaluation["aggregates"][0]["aggregate_inputs"]] == [
        "test/0", "test/1", "test/2", "test/3",
    ]
    blob = store.read(request_id=uuid4().hex, record="evaluation_blob",
                      evaluation_id=evaluation["evaluation_id"], name="predictions.json")
    assert json.loads(blob.blobs[blob.payload["digest"]]) == {"test/0": 0, "test/1": 1, "test/2": 1, "test/3": 0}

    source = {
        "input_kind": "evaluation_blob", "input_blob_evaluation_id": evaluation["evaluation_id"],
        "input_blob_name": "predictions.json",
    }
    rescored = _start(store, project, _eval_config(config), evaluation_input=source)
    _wait(store, rescored)
    result = _evaluation(store, rescored)
    assert {field: result[field] for field in source} == source
    assert result["aggregates"][0]["value"] == summary
    assert {row["sample_id"]: row["value"]["prediction"] for row in result["measurements"]} == json.loads(
        blob.blobs[blob.payload["digest"]],
    )
    evaluator_log, = (
        log for log in _read(store, "logs", run_id=run_id)["logs"] if log["name"] == "evaluators"
    )
    log = store.read(request_id=uuid4().hex, record="log", log_id=evaluator_log["log_id"])
    assert json.loads(log.blobs[log.payload["digest"]]) == ["evaluator"]


def test_continuation_keeps_shuffle_and_transform_state(store_project):
    store, project = store_project
    (project / "src/random_scale.py").write_text(
        """
import numpy as np
from automl.transform import Transform, TransformResult

class RandomScale(Transform):
    stateful = True

    def __init__(self, settings):
        self.rng = np.random.default_rng(settings["seed"])

    def apply(self, data, *, reproduction=None):
        if reproduction is None:
            reproduction = {"scale": self.rng.uniform(0.8, 1.2)}
        return TransformResult(np.asarray(data) * reproduction["scale"], reproduction)

    def export_state(self):
        return self.rng.bit_generator.state

    def import_state(self, state):
        self.rng.bit_generator.state = state
""",
        encoding="utf-8",
    )
    config = _train_config(_config())
    _component(config, "transform").update(class_name="random_scale.RandomScale", settings={"seed": 23})
    _component(config, "trainer")["settings"].update(rounds=4, save_every=2)
    original = _start(store, project, config)
    _wait(store, original)
    first, final = _read(store, "checkpoints", run_id=original)["checkpoints"]
    continued = _start(store, project, config, origin_run_id=original, link_kind="continuation",
                       link_checkpoint_id=first["checkpoint_id"])
    _wait(store, continued)
    history = _read(store, "run", run_id=continued)
    assert (history["origin_run_id"], history["link_checkpoint_id"]) == (original, first["checkpoint_id"])
    repeated, finished = _read(store, "checkpoints", run_id=continued)["checkpoints"]
    _, before = _checkpoint(store, first["checkpoint_id"])
    _, resumed = _checkpoint(store, repeated["checkpoint_id"])
    assert resumed["training"] == before["training"]
    assert resumed["models"] == before["models"]
    assert resumed["progress"] == {
        **before["progress"], "validation_evaluation_id": _evaluation(store, original, 2)["evaluation_id"],
    }
    assert [item["ordinal"] for item in _read(store, "evaluations", run_id=continued)["evaluations"]] == [4]
    assert finished["state_digest"] == final["state_digest"]
    point, state = _checkpoint(store, finished["checkpoint_id"])
    _assert_extent(point, 8)
    assert "transform" in state["training"]["transform_states"]
    original_usage = _read(store, "usages", run_id=original)["usages"][8:]
    continued_usage = _read(store, "usages", run_id=continued)["usages"]
    assert [usage["position"] for usage in continued_usage] == list(range(1, 9))
    fields = ("version_id", "sample_id", "conditions")
    assert [tuple(row[key] for key in fields) for row in continued_usage] == [
        tuple(row[key] for key in fields) for row in original_usage
    ]


@pytest.mark.parametrize(("boundary", "stopped_at"), [
    ("update", 2), ("update", 4), ("measurement", 4), ("validation", 4),
], ids=["unscheduled", "scheduled", "partial-validation", "scored"])
def test_stop_keeps_xor_round_and_validation_schedule(store_project, boundary, stopped_at):
    store, project = store_project
    (project / "src/pausing_xor.py").write_text(
        """
import time
from automl import runtime
from examples.xor.components.learning import MiniBatch as MiniBatchUpdates
from examples.xor.store_components.learning import MiniBatch
from examples.xor.store_components.scoring import ErrorRate

def stop_here():
    runtime.record_log("controlled-stop", b"XOR reached the requested boundary")
    deadline = time.monotonic() + 20.0
    while not runtime.stop_requested():
        if time.monotonic() >= deadline:
            raise RuntimeError("test did not request a stop")
        time.sleep(0.02)

class PausedUpdates(MiniBatchUpdates):
    def update_round(self, model, transform, version, features, labels, ids, rng, round_number, record_batch):
        loss = super().update_round(model, transform, version, features, labels, ids, rng, round_number, record_batch)
        if round_number == self.pause_at:
            stop_here()
        return loss

class PausedTrainer(MiniBatch):
    algorithm = PausedUpdates

    def __init__(self, settings):
        settings = settings.copy()
        pause_at = settings.pop("pause_at", None)
        super().__init__(settings)
        self.training.pause_at = pause_at

class PausedValidation(ErrorRate):
    def __init__(self, settings):
        settings = settings.copy()
        self.boundary = settings.pop("pause_at", None)
        super().__init__(settings)

    def measure(self, samples, predict, *, record_result, **kwargs):
        def record_then_pause(*args):
            record_result(*args)
            if self.boundary == "measurement":
                stop_here()

        return super().measure(samples, predict, record_result=record_then_pause, **kwargs)

    def score(self, components, **kwargs):
        report = super().score(components, **kwargs)
        if self.boundary == "validation":
            stop_here()
        return report
""",
        encoding="utf-8",
    )
    config = _config()
    trainer = _component(config, "trainer")
    trainer["class_name"] = "pausing_xor.PausedTrainer"
    trainer["settings"].update(rounds=8, save_every=4, target_score=-1.0 if boundary == "validation" else 0.0)
    _component(config, "validation")["class_name"] = "pausing_xor.PausedValidation"
    normal = _start(store, project, config)
    _wait(store, normal)

    paused = deepcopy(config)
    component = "trainer" if boundary == "update" else "validation"
    _component(paused, component)["settings"]["pause_at"] = stopped_at if boundary == "update" else boundary
    run_id = _start(store, project, paused)
    reader = Store(PROJECT / "data/mock/store" / project.parent.name / "original", read_only=True)
    deadline = time.monotonic() + 30
    try:
        while not any(row["name"] == "controlled-stop" for row in _read(reader, "logs", run_id=run_id)["logs"]):
            assert time.monotonic() < deadline, "XOR trainer did not reach the controlled stop boundary"
            time.sleep(0.05)
    finally:
        store.stop(request_id=uuid4().hex, run_id=run_id)
    status = _wait(store, run_id, "interrupted")
    assert [(stage["kind"], stage["state"]) for stage in status["stages"]] == [
        ("train", "interrupted"), ("evaluate", "skipped"),
    ]
    point, = _read(reader, "checkpoints", run_id=run_id)["checkpoints"]
    saved, state = _checkpoint(reader, point["checkpoint_id"])
    assert saved["ordinal"] == state["training"]["rounds"] == stopped_at
    assert state["progress"]["validation_scheduled"] == (stopped_at == 4)
    _assert_extent(saved, 4 * stopped_at)
    if boundary == "update":
        assert not _read(reader, "evaluations", run_id=run_id)["evaluations"]
    else:
        observed = _evaluation(reader, run_id, stopped_at)
        if boundary == "measurement":
            assert len(observed["measurements"]) == 1 and observed["aggregates"] == []
        else:
            assert len(observed["measurements"]) == 4 and observed["aggregates"][0]["value"]["complete"]

    continued = _start(store, project, config, origin_run_id=run_id, link_kind="continuation",
                       link_checkpoint_id=point["checkpoint_id"])
    _wait(store, continued)
    expected_round = 8 if boundary == "validation" else 4
    actual_point = _last_point(reader, continued)
    reference_point = _last_point(reader, normal)
    assert actual_point["ordinal"] == reference_point["ordinal"] == expected_round
    assert actual_point["state_digest"] == reference_point["state_digest"]
    remaining = _read(reader, "usages", run_id=normal)["usages"][4 * stopped_at:]
    resumed_usage = _read(reader, "usages", run_id=continued)["usages"]
    fields = ("version_id", "sample_id", "conditions")
    assert [{key: row[key] for key in fields} for row in resumed_usage] == [
        {key: row[key] for key in fields} for row in remaining
    ]
    assert [row["ordinal"] for row in _read(reader, "evaluations", run_id=continued)["evaluations"]] == [
        expected_round, -1,
    ]
    final = _evaluation(reader, continued)
    assert final["input_checkpoint_id"] == actual_point["checkpoint_id"]
    assert final["aggregates"][0]["value"] == _evaluation(reader, normal)["aggregates"][0]["value"]


def test_stop_during_xor_round_does_not_publish_a_partial_checkpoint(store_project):
    store, project = store_project
    (project / "src/pausing_transform.py").write_text(
        """
import time
from automl import runtime
from examples.xor.store_components.data import Identity


class PauseInSecondBatch(Identity):
    def __init__(self, settings):
        super().__init__(settings)
        self.calls = 0

    def apply(self, data, *, reproduction=None):
        self.calls += 1
        if self.calls == 2:
            runtime.record_log("within-round", b"one batch completed")
            deadline = time.monotonic() + 30
            while not runtime.stop_requested():
                if time.monotonic() >= deadline:
                    raise RuntimeError("test did not request a stop")
                time.sleep(0.025)
            raise runtime.Interrupted("transform stopped in second batch")
        return super().apply(data, reproduction=reproduction)
""",
        encoding="utf-8",
    )
    config = _train_config(_config())
    _component(config, "transform")["class_name"] = "pausing_transform.PauseInSecondBatch"
    _component(config, "trainer")["settings"].update(rounds=2, save_every=2, batch_size=2)
    run = _start(store, project, config)

    reader = Store(PROJECT / "data/mock/store" / project.parent.name / "original", read_only=True)
    deadline = time.monotonic() + 30
    try:
        while not any(row["name"] == "within-round" for row in reader.read(record="logs", run_id=run).payload["logs"]):
            assert time.monotonic() < deadline, "XOR did not reach the second batch"
            time.sleep(0.05)
    finally:
        store.stop(request_id=uuid4().hex, run_id=run)
    _wait(store, run, "interrupted")
    rows = reader.read(record="usages", run_id=run).payload["usages"]
    assert [row["conditions"]["round"] for row in rows] == [1, 1]
    assert reader.read(record="checkpoints", run_id=run).payload["checkpoints"] == []


@pytest.mark.parametrize("batch_size", [1, 2])
def test_xor_finite_loss_survives_batch_and_round_aggregation(store_project, batch_size):
    store, project = store_project
    config = _train_config(_config())
    config["components"] = [item for item in config["components"] if item["role"] != "evaluator"]
    _component(config, "trainer")["settings"].update(rounds=1, save_every=1, batch_size=batch_size)
    _component(config, "dataset")["settings"]["splits"]["train"] = [[0, 0, 0], [0, 0, 0]]
    expected = 1e308
    _component(config, "model")["settings"]["bias"] = expected

    run = _start(store, project, config)
    _wait(store, run)
    point = _last_point(store, run)
    cp, state = _checkpoint(store, point["checkpoint_id"])
    assert math.isfinite(cp["progress"]["loss"]) and cp["progress"]["loss"] == expected
    assert state["models"]["model"]["bias"] == expected
    _assert_extent(cp, 2)


@pytest.mark.parametrize(("hidden_bias", "output_weight", "target", "rate"), [
    (-20, 1.0, 0, 1e18),
    (20, 1.0, 0, 1e18),
    (-400, 1e308, 1, 1.0),
    (400, 1e308, 0, 1.0),
])
def test_saturated_tiny_mlp_retains_nonzero_hidden_gradient(hidden_bias, output_weight, target, rate):
    model = TinyMLP(width=1)
    model.load_state_dict({
        "hidden_weight": [[0.0], [0.0]],
        "hidden_bias": [hidden_bias],
        "output_weight": [output_weight],
        "output_bias": 0.0,
    })
    loss = model.update([[1, 0]], [target], rate)
    with localcontext() as context:
        context.prec = 90
        twice_exponential = Decimal(2 * hidden_bias).exp()
        hidden = (twice_exponential - 1) / (twice_exponential + 1)
        sign = 1 - 2 * target
        weight = Decimal(output_weight)
        signed_logit = sign * weight * hidden
        signed_residual = sign / (1 + (-signed_logit).exp())
        slope = 4 * twice_exponential / (twice_exponential + 1)**2
        expected = float(-Decimal(rate) * signed_residual * weight * slope)
    actual = model.state_dict()["hidden_weight"][0][0]
    assert math.isfinite(loss) and math.isfinite(actual) and math.isfinite(expected)
    assert math.isclose(actual, expected, rel_tol=1e-14, abs_tol=0.0)


def test_xor_continuation_rejects_lossy_shuffle_state(store_project):
    store, project = store_project
    (project / "src/rng_fixture.py").write_text("""
import numpy as np

from automl import runtime
from automl.experiment.state import encode_states


class FractionalShuffle:
    def __init__(self, settings):
        pass

    def run(self, components):
        rng = np.random.default_rng(17).bit_generator.state
        rng["state"]["state"] = 42.25
        progress = {"rounds": 1, "validation_scheduled": False}
        state = encode_states({"model": components["model"].state_dict()}, {"rounds": 1, "rng": rng}, progress)
        runtime.record_checkpoint(1, progress, state, [])
""", encoding="utf-8")
    config = _train_config(_config())
    fixture = deepcopy(config)
    _component(fixture, "trainer").update(class_name="rng_fixture.FractionalShuffle", settings={})
    first = _start(store, project, fixture)
    _wait(store, first)
    point = _last_point(store, first)

    later = _start(store, project, config, origin_run_id=first, link_kind="continuation",
                   link_checkpoint_id=point["checkpoint_id"])
    status = _wait(store, later, "failed")
    assert "invalid XOR shuffle generator state" in status["stages"][0]["reason"]
    assert not _read(store, "checkpoints", run_id=later)["checkpoints"]
    assert not _read(store, "usages", run_id=later)["usages"]


def test_xor_scorer_propagates_component_interruption(store_project):
    store, project = store_project
    (project / "src/interrupted_predictor.py").write_text("""
from automl import runtime
from examples.xor.store_components.model import ProductLogistic


class InterruptedPredictor(ProductLogistic):
    def predict(self, features):
        if features[0, 0] == 1:
            raise runtime.Interrupted("Predictor reached an interruption boundary")
        return super().predict(features)
""", encoding="utf-8")
    config = _config()
    config["components"] = [item for item in config["components"] if item["name"] != "validation"]
    _component(config, "trainer")["settings"].update(rounds=1)
    _component(config, "dataset")["settings"]["splits"]["test"] = [[0, 1, 1], [1, 1, 1], [2, 1, 1]]
    _component(config, "model")["class_name"] = "interrupted_predictor.InterruptedPredictor"
    _component(config, "evaluator")["settings"].update(on_error="continue", min_count=1)

    run = _start(store, project, config)
    # A component's exception without an operator's stop request is a stage failure.
    status = _wait(store, run, "failed")
    assert [stage["state"] for stage in status["stages"]] == ["succeeded", "failed"]
    assert status["stages"][1]["reason"] == "Predictor reached an interruption boundary"
    evaluation = _evaluation(store, run)
    assert evaluation["input_checkpoint_id"] == _last_point(store, run)["checkpoint_id"]
    assert [row["sample_id"] for row in evaluation["measurements"]] == ["test/0"]
    assert not evaluation["aggregates"] and not evaluation["evaluation_blobs"]
    call, = _read(store, "evaluation_calls", run_id=run)["evaluation_calls"]
    assert call["outcome"] == "raised" and call["exception_type"] == "automl.runtime.Interrupted"
    assert evaluation["measurements"][0]["evaluation_call_id"] == call["evaluation_call_id"]


def test_xor_invalid_batch_keeps_only_previous_usage(store_project):
    store, project = store_project
    (project / "src/invalid_loss.py").write_text("""
from examples.xor.store_components.model import ProductLogistic


class InvalidLossOnSecondBatch(ProductLogistic):
    calls = 0

    def update(self, features, labels, rate):
        self.calls += 1
        if self.calls == 2:
            return float("nan")
        return super().update(features, labels, rate)
""", encoding="utf-8")
    config = _train_config(_config())
    config["components"] = [item for item in config["components"] if item["role"] != "evaluator"]
    _component(config, "trainer")["settings"].update(rounds=1, save_every=1, batch_size=2)
    _component(config, "model")["class_name"] = "invalid_loss.InvalidLossOnSecondBatch"

    run = _start(store, project, config)
    status = _wait(store, run, "failed")
    assert status["stages"][0]["reason"] == "non-finite XOR training loss at round 1"
    usages = _read(store, "usages", run_id=run)["usages"]
    assert [(row["position"], row["conditions"]["batch"]) for row in usages] == [(1, 1), (2, 1)]
    assert not _read(store, "checkpoints", run_id=run)["checkpoints"]


def test_xor_rejects_an_unrestorable_transform_state_before_publication(store_project):
    store, project = store_project
    (project / "src/bad_transform.py").write_text(
        """
from examples.xor.store_components.data import Identity


class BadState(Identity):
    stateful = True

    def export_state(self):
        return {"count": -1}

    def import_state(self, state):
        if type(state["count"]) is not int or state["count"] < 0:
            raise ValueError("invalid XOR transform count")
""",
        encoding="utf-8",
    )
    config = _train_config(_config())
    _component(config, "transform")["class_name"] = "bad_transform.BadState"
    _component(config, "trainer")["settings"].update(rounds=1, save_every=1)
    run = _start(store, project, config)
    _wait(store, run, "failed")
    assert not _read(store, "checkpoints", run_id=run)["checkpoints"]
    log = next(row for row in _read(store, "logs", run_id=run)["logs"] if row["name"] == "stderr")
    result = store.read(record="log", log_id=log["log_id"])
    assert b"invalid XOR transform count" in result.blobs[log["digest"]]


def test_continuation_retains_the_observed_stop_decision_across_runs(store_project):
    store, project = store_project
    config = _train_config(_config())
    trainer = _component(config, "trainer")["settings"]
    trainer.update(rounds=8, save_every=4, target_score=0.0)
    origin = _start(store, project, config)
    _wait(store, origin)
    point = _last_point(store, origin)
    result_id = _evaluation(store, origin, 4)["evaluation_id"]
    evaluated_checkpoint_id = point["checkpoint_id"]
    for attempt in range(2):
        run = _start(store, project, config, origin_run_id=origin, link_kind="continuation",
                     link_checkpoint_id=point["checkpoint_id"])
        _wait(store, run)
        assert not _read(store, "usages", run_id=run)["usages"]
        assert not _read(store, "evaluations", run_id=run)["evaluations"]
        point, = _read(store, "checkpoints", run_id=run)["checkpoints"]
        assert point["ordinal"] == 4 and point["progress"]["validation_evaluation_id"] == result_id
        origin = run
        if attempt == 0:
            store.delete_checkpoint_state(request_id=uuid4().hex, checkpoint_id=evaluated_checkpoint_id)

    trainer["target_score"] = -1.0
    run = _start(store, project, config, origin_run_id=origin, link_kind="continuation",
                 link_checkpoint_id=point["checkpoint_id"])
    _wait(store, run)
    assert len(_read(store, "usages", run_id=run)["usages"]) == 16
    validation, = _read(store, "evaluations", run_id=run)["evaluations"]
    assert validation["ordinal"] == 8


@pytest.mark.parametrize("metric", ["accuracy", "error_rate"])
def test_continuation_applies_current_binary_metric_to_a_completed_validation(store_project, metric):
    store, project = store_project
    config = _train_config(_config())
    trainer = _component(config, "trainer")["settings"]
    validator = _component(config, "validation")
    trainer.update(rounds=1, save_every=1)
    if metric == "error_rate":
        trainer.update(selection_metric="accuracy", minimize=False)
        validator["class_name"] = "examples.xor.store_components.scoring.Accuracy"
    origin = _start(store, project, config)
    _wait(store, origin)
    point = _last_point(store, origin)
    report = _evaluation(store, origin, 1)
    result = report["aggregates"][0]["value"]
    assert (result["correct"], result["count"]) == (4, 4)
    assert metric not in result

    is_error_rate = metric == "error_rate"
    trainer.update(rounds=2, selection_metric=metric, minimize=is_error_rate,
                   target_score=0.0 if is_error_rate else 1.0)
    validator["class_name"] = (
        "examples.xor.store_components.scoring.ErrorRate" if is_error_rate
        else "examples.xor.store_components.scoring.Accuracy"
    )
    run = _start(store, project, config, origin_run_id=origin, link_kind="continuation",
                 link_checkpoint_id=point["checkpoint_id"])
    _wait(store, run)
    point, = _read(store, "checkpoints", run_id=run)["checkpoints"]
    assert point["ordinal"] == 1 and point["progress"]["validation_evaluation_id"] == report["evaluation_id"]
    assert not _read(store, "usages", run_id=run)["usages"]
    assert not _read(store, "evaluations", run_id=run)["evaluations"]


@pytest.mark.parametrize(
    "linked, delete_source", [(False, False), (True, False), (True, True)],
    ids=["unrelated-run", "different-model-on-valid-link", "different-model-after-source-deletion"],
)
def test_continuation_rejects_validation_reference_for_a_different_checkpoint(store_project, linked, delete_source):
    store, project = store_project
    config = _train_config(_config())
    trainer = _component(config, "trainer")["settings"]
    trainer.update(rounds=1, save_every=1, selection_metric="accuracy", minimize=False)
    _component(config, "validation")["class_name"] = "examples.xor.store_components.scoring.Accuracy"
    run = _start(store, project, config)
    _wait(store, run)
    source = _last_point(store, run)
    evaluation = _evaluation(store, run, 1)
    assert evaluation["aggregates"][0]["value"]["correct"] == 4

    (project / "src/injected_state.py").write_text(
        "import json\n"
        "from automl import runtime\n"
        "class Trainer:\n"
        "    def __init__(self, settings):\n"
        "        self.settings = settings\n"
        "    def run(self, components):\n"
        "        source = runtime.read('checkpoint', checkpoint_id=self.settings['checkpoint_id'])\n"
        "        state = json.loads(source.blobs[source.payload['state_digest']])\n"
        "        state['models']['model'] = {'weight': 1.0, 'bias': 0.0}\n"
        "        state['progress']['validation_evaluation_id'] = self.settings['evaluation_id']\n"
        "        runtime.record_checkpoint(1, state['progress'], json.dumps(state).encode(), [])\n"
    )
    injected = deepcopy(config)
    _component(injected, "trainer").update(class_name="injected_state.Trainer", settings={
        "checkpoint_id": source["checkpoint_id"], "evaluation_id": evaluation["evaluation_id"],
    })
    link = {"origin_run_id": run, "link_kind": "continuation",
            "link_checkpoint_id": source["checkpoint_id"]} if linked else {}
    owner = _start(store, project, injected, **link)
    _wait(store, owner)
    point = _last_point(store, owner)
    if delete_source:
        store.delete_checkpoint_state(request_id=uuid4().hex, checkpoint_id=source["checkpoint_id"])
        removed = store.read(record="checkpoint", checkpoint_id=source["checkpoint_id"])
        assert removed.payload["state_digest"] is None and removed.blobs == {}
    # The incompatible reference must fail before recording an initial copied point or any update.
    trainer.update(rounds=2, target_score=1.0)
    continuation = _start(store, project, config, origin_run_id=owner, link_kind="continuation",
                          link_checkpoint_id=point["checkpoint_id"])
    state = _wait(store, continuation, "failed")
    assert "does not match checkpoint validation history" in state["stages"][0]["reason"]
    assert not _read(store, "checkpoints", run_id=continuation)["checkpoints"]
    assert not _read(store, "usages", run_id=continuation)["usages"]


@pytest.mark.parametrize("partial", [False, True], ids=["model-default", "selected-weights"])
def test_initialization_starts_new_training_state(store_project, partial):
    store, project = store_project
    config = _train_config(_config())
    trainer = _component(config, "trainer")["settings"]
    trainer.update(rounds=2, save_every=1)
    original = _start(store, project, config)
    _wait(store, original)
    source = _last_point(store, original)
    _, saved = _checkpoint(store, source["checkpoint_id"])
    params = saved["models"]["model"]

    trainer.update(rounds=1, seed=54, batch_size=4)
    _component(config, "model")["settings"]["bias"] = 0.7
    if partial:
        trainer["retain_parameters"] = ["weight"]
    inputs = [{"checkpoint_id": source["checkpoint_id"], "component_name": "model"}]
    child = _start(store, project, config, link_kind="initialization", initialization_inputs=inputs)
    _wait(store, child)
    run = _read(store, "run", run_id=child)
    assert run["origin_run_id"] is None
    assert run["initialization_inputs"] == [{"run_id": child, **inputs[0]}]
    point, state = _checkpoint(store, _last_point(store, child)["checkpoint_id"])
    assert point["ordinal"] == state["training"]["rounds"] == 1
    _assert_extent(point, 4)

    rng = np.random.default_rng(54)
    order = rng.permutation(4)
    rows = np.asarray(_component(config, "dataset")["settings"]["splits"]["train"])[order]
    expected = ProductLogistic(weight=params["weight"], bias=0.7 if partial else params["bias"])
    expected.update(rows[:, :2], rows[:, 2], trainer["rate"])
    assert state["models"]["model"] == expected.state_dict()
    assert state["training"]["rng"] == rng.bit_generator.state


@pytest.mark.parametrize("minimum,predictions,expected", [
    (None, {"test/0": 0, "test/1": 1, "test/2": 1, "unknown": 0}, "failed"),
    (3, {"test/0": 0, "test/1": 1, "test/2": 1, "unknown": 0}, "succeeded"),
    (None, {}, "failed"),
])
def test_incomplete_external_predictions_keep_the_available_measurements(store_project, minimum, predictions, expected):
    store, project = store_project
    config = _eval_config(_config())
    scorer = _component(config, "evaluator")["settings"]
    scorer.update(on_error="continue", min_count=minimum)
    content = json_bytes(predictions)
    run_id = _start(store, project, config, prediction={
        "component_name": "dataset", "version_id": "supplied", "sample_id": "predictions",
        "split": "test", "content": content,
    })
    _wait(store, run_id, expected)
    evaluation = _evaluation(store, run_id)
    assert (evaluation["input_kind"], evaluation["input_version_id"]) == ("prediction", "supplied")
    value = evaluation["aggregates"][0]["value"]
    count = len(predictions) - ("unknown" in predictions)
    assert (value["count"], value["failed_count"], value["extra_prediction_count"]) == (count, 4 - count, int(bool(count)))
    assert value["error_rate"] == (0.0 if count else None)
    assert value["provisional"] is (expected == "failed")
    sample = store.read(request_id=uuid4().hex, record="sample", version_id="supplied", sample_id="predictions")
    assert sample.blobs[sample.payload["digest"]] == content
    if count:
        config_input = {
            "input_kind": "measurement", "input_measurement_evaluation_id": evaluation["evaluation_id"],
            "input_measurement_version_id": value["dataset_version"], "input_measurement_sample_id": "test/0",
        }
        scorer["min_count"] = 1
        rescore = _start(store, project, config, evaluation_input=config_input)
        _wait(store, rescore)
        result = _evaluation(store, rescore)
        assert result["input_measurement_sample_id"] == "test/0"
        assert result["aggregates"][0]["value"]["count"] == 1


@pytest.mark.parametrize("content,reason", [
    (b'{"test/0":0,"test/0":1}', "duplicate XOR prediction ID"),
    (b'{"test/0":', "Expecting value"),
])
def test_malformed_predictions_fail_before_writing_measurements(store_project, content, reason):
    store, project = store_project
    run_id = _start(store, project, _eval_config(_config()), prediction={
        "component_name": "dataset", "version_id": "supplied", "sample_id": "predictions",
        "split": "test", "content": content,
    })
    status = _wait(store, run_id, "failed")
    assert reason in status["stages"][0]["reason"]
    assert _read(store, "evaluations", run_id=run_id) == {"evaluations": []}
    stage, = _read(store, "run", run_id=run_id)["stages"]
    assert stage["input_version_id"] == "supplied"


@pytest.mark.parametrize("min_count,expected", [(None, "succeeded"), (5, "skipped")])
def test_best_checkpoint_requires_complete_validation(store_project, min_count, expected):
    store, project = store_project
    config = _config()
    _component(config, "trainer")["settings"].update(rounds=4, save_every=2, final_checkpoint="best")
    _component(config, "validation")["settings"]["min_count"] = min_count
    run_id = _start(store, project, config)
    status = _wait(store, run_id)
    assert status["stages"][1]["state"] == expected
    if expected == "succeeded":
        point = _read(store, "checkpoints", run_id=run_id)["checkpoints"][0]
        assert _evaluation(store, run_id)["input_checkpoint_id"] == point["checkpoint_id"]
    else:
        assert [row["ordinal"] for row in _read(store, "evaluations", run_id=run_id)["evaluations"]] == [2, 4]


def test_overflowing_xor_product_is_not_recorded_as_a_prediction(store_project):
    store, project = store_project
    config = _config()
    _component(config, "trainer")["settings"].update(rounds=1)
    _component(config, "evaluator")["settings"]["on_error"] = "continue"
    splits = _component(config, "dataset")["settings"]["splits"]
    splits["train"] = [[0.0, 0.0, 1]]
    splits["test"] = [[1e100, 1e100, 1], [1e200, 1e200, 1], [0.0, 0.0, 1]]
    run = _start(store, project, config)
    status = _wait(store, run, "failed")
    assert [stage["state"] for stage in status["stages"]] == ["succeeded", "failed"]

    reader = Store(PROJECT / "data/mock/store" / project.parent.name / "original", read_only=True)
    point = _last_point(reader, run)
    _, state = _checkpoint(reader, point["checkpoint_id"])
    assert state["models"]["model"] == {"weight": 0.0, "bias": 0.2}
    evaluation = _evaluation(reader, run)
    assert evaluation["input_checkpoint_id"] == point["checkpoint_id"]
    assert [(row["sample_id"], row["value"]["prediction"]) for row in evaluation["measurements"]] == [
        ("test/0", 1), ("test/2", 1),
    ]
    value = evaluation["aggregates"][0]["value"]
    assert value["count"] == value["correct"] == 2
    assert value["planned_count"] == 3 and value["failed_count"] == 1
    assert value["provisional"] is True and value["complete"] is False
    assert value["failed"] == [
        {"sample_id": "test/1", "reason": "non-finite XOR product feature", "attempts": 1},
    ]
    output = reader.read(record="evaluation_blob", evaluation_id=evaluation["evaluation_id"], name="predictions.json")
    assert json.loads(output.blobs[output.payload["digest"]]) == {"test/0": 1, "test/2": 1}


def test_csv_product_target_quickly_reaches_accuracy_and_evaluates_the_same_version(store_project):
    store, project = store_project
    config = _config("product_target.yaml")
    data = _component(config, "dataset")["settings"]
    data["sha256"] = sha256((project / data["path"]).read_bytes()).hexdigest()
    run_id = _start(store, project, config)
    # This case records the full CSV and several hundred uses and measurements.
    _wait(store, run_id, timeout=180)
    point = _last_point(store, run_id)
    assert point["ordinal"] == 1
    validation = _evaluation(store, run_id, 1)["aggregates"][0]["value"]
    assert (validation["count"], validation["accuracy"]) == (96, 1.0)

    score = _config("evaluate.yaml")
    score["components"].remove(_component(score, "model"))
    score["components"].append(_component(config, "model"))
    target = {"input_kind": "checkpoint", "input_checkpoint_id": point["checkpoint_id"]}
    evaluated = _start(store, project, score, evaluation_input=target)
    _wait(store, evaluated, timeout=180)
    evaluation = _evaluation(store, evaluated)
    report = evaluation["aggregates"][0]["value"]
    assert evaluation["input_checkpoint_id"] == point["checkpoint_id"]
    assert (report["count"], report["accuracy"], report["split"]) == (96, 1.0, "test")
    version_id = report["dataset_version"]
    assert version_id == validation["dataset_version"]
    version = _read(store, "version", version_id=version_id)
    assert (version["kind"], len(version["samples"]), version["run_id"]) == ("bytes", 512, run_id)
    sample = store.read(request_id=uuid4().hex, record="sample", version_id=version_id, sample_id="104")
    assert sample.blobs[sample.payload["digest"]].startswith(b"104,")


def test_checkpoint_is_measured_with_the_selected_model_code_and_settings(store_project):
    store, project = store_project
    module = "src/variant.py"

    def implementation(reverse):
        return f"""from examples.xor.store_components.model import ProductLogistic


class Variant(ProductLogistic):
    def __init__(self, settings):
        settings = settings.copy()
        self.complement = settings.pop("complement")
        super().__init__(settings)

    def predict(self, features):
        predictions = super().predict(features)
        return 1 - predictions if self.complement != {reverse!r} else predictions
"""

    original_code = implementation(False)
    changed_code = implementation(True)
    source = project / module
    source.write_text(original_code, encoding="utf-8")
    config = _train_config(_config())
    model_config = _component(config, "model")
    model_config.update(class_name="variant.Variant", settings={"complement": False})
    _component(config, "trainer")["settings"].update(rounds=4, save_every=2)
    created = _start(store, project, config)
    _wait(store, created)
    # Select an earlier retained point explicitly.
    point = min(_read(store, "checkpoints", run_id=created)["checkpoints"], key=lambda item: item["ordinal"])
    checkpoint_id = point["checkpoint_id"]
    target = {"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id}

    score = _eval_config(config)
    matched = _start(store, project, score, evaluation_input=target)
    _wait(store, matched)
    _component(score, "model")["settings"]["complement"] = True
    changed_settings = _start(store, project, score, evaluation_input=target)
    _wait(store, changed_settings)
    _component(score, "model")["settings"]["complement"] = False
    source.write_text(changed_code, encoding="utf-8")
    changed_model = _start(store, project, score, evaluation_input=target)
    _wait(store, changed_model)

    _component(score, "model").update(
        class_name="examples.xor.store_components.model.TinyMLP", settings={},
    )
    incompatible = _start(store, project, score, evaluation_input=target)
    status = _wait(store, incompatible, expected="failed")
    assert "checkpoint must contain exactly" in status["stages"][0]["reason"]

    source.unlink()
    reader = Store(store._database.root, read_only=True)
    saved = reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    assert saved.payload["run_id"] == created
    digest = saved.payload["state_digest"]
    assert digest == point["state_digest"] == sha256(saved.blobs[digest]).hexdigest()
    state = decode_states(saved.blobs[digest])["models"]["model"]
    rows = _component(config, "dataset")["settings"]["splits"]["test"]
    logits = [state["weight"] * x * y + state["bias"] for x, y, _ in rows]
    assert np.isfinite(logits).all()
    expected = {f"test/{index}": int(value >= 0) for index, value in enumerate(logits)}
    assert list(expected.values()) == [label for _, _, label in rows]

    original = reader.read(record="run", run_id=created)
    original_digest = original.payload["source_digest"]
    version_id = None
    for run_id, code, settings, complement in (
        (created, original_code, False, False),
        (matched, original_code, False, False),
        (changed_settings, original_code, True, True),
        (changed_model, changed_code, False, True),
    ):
        run = reader.read(record="run", run_id=run_id)
        model = _component(run.payload, "model")
        assert (model["class_name"], model["settings"]) == ("variant.Variant", {"complement": settings})
        source_digest = run.payload["source_digest"]
        assert (source_digest == original_digest) == (code == original_code)
        with ZipFile(BytesIO(run.blobs[source_digest])) as archive:
            assert archive.read(module).decode() == code
        if run_id == created:
            continue
        entry, = reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
        evaluation_id = entry["evaluation_id"]
        evaluation = reader.read(record="evaluation", evaluation_id=evaluation_id).payload
        assert evaluation["input_checkpoint_id"] == checkpoint_id
        predictions = {key: 1 - value if complement else value for key, value in expected.items()}
        assert {r["sample_id"]: r["value"]["prediction"] for r in evaluation["measurements"]} == predictions
        summary = evaluation["aggregates"][0]["value"]
        assert (summary["split"], summary["count"], summary["error_rate"]) == ("test", 4, float(complement))
        if version_id is None:
            version_id = summary["dataset_version"]
        assert summary["dataset_version"] == version_id
        blob = reader.read(record="evaluation_blob", evaluation_id=evaluation_id, name="predictions.json")
        assert json.loads(blob.blobs[blob.payload["digest"]]) == predictions


@pytest.mark.parametrize(("filename", "overrides", "batches"), [
    ("full_batch.yaml", {}, 1),
    ("minibatch.yaml", {"batch_size": 2}, 2),
])
def test_tiny_mlp_configs_run_training_and_test(store_project, filename, overrides, batches):
    store, project = store_project
    config = _config(filename)
    csv = project / _component(config, "dataset")["settings"]["path"]
    header, *rows = csv.read_bytes().splitlines(keepends=True)
    # Keep one sample per split and quadrant while exercising the shipped configuration.
    rows = [row for row in rows if int(row.split(b",", 1)[0]) % 128 in (0, 80, 104)]
    csv.write_bytes(header + b"".join(rows))
    _component(config, "trainer")["settings"].update(rounds=2, save_every=1, **overrides)
    run_id = _start(store, project, config)
    _wait(store, run_id)
    point = _last_point(store, run_id)
    saved, state = _checkpoint(store, point["checkpoint_id"])
    _assert_extent(saved, 8)
    usages = _read(store, "usages", run_id=run_id)["usages"]
    assert {usage["conditions"]["batch"] for usage in usages} == set(range(1, batches + 1))
    assert np.shape(state["models"]["model"]["hidden_weight"]) == (2, 8)
    evaluation = _evaluation(store, run_id)
    assert evaluation["input_checkpoint_id"] == saved["checkpoint_id"]
    assert evaluation["aggregates"][0]["value"]["count"] == 4


def test_csv_checksum_mismatch_fails_before_version_registration(store_project):
    store, project = store_project
    config = _config("product_target.yaml")
    _component(config, "dataset")["settings"]["sha256"] = "0" * 64
    run_id = _start(store, project, config)
    status = _wait(store, run_id, "failed")
    assert "XOR CSV checksum mismatch" in status["stages"][0]["reason"]
    assert _read(store, "versions") == {"versions": []}
