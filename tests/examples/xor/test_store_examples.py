"""Exercise the shipped XOR configurations through Store and the frozen child."""

import json
import shutil
import time
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pytest
import yaml

from automl.dataset.catalog import json_bytes
from automl.experiment import Store
from automl.experiment.state import decode_states
from examples.xor.components.model import ProductLogistic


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
        try:
            yield Store(root / "original"), project
        finally:
            shutil.rmtree(work)


def _config(filename="inline.yaml"):
    return yaml.safe_load((CONFIGS / filename).read_text(encoding="utf-8"))


def _component(config, name):
    return next(component for component in config["components"] if component["name"] == name)


def _start(store, project, config, **fields):
    return store.start(request_id=uuid4().hex, project_root=project, **config, **fields).payload["run_id"]


def _wait(store, run_id, expected="succeeded"):
    state = store.wait(request_id=uuid4().hex, run_id=run_id, timeout=45).payload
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
    assert repeated["state_digest"] == first["state_digest"]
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


def test_stop_keeps_xor_round_boundary_for_continuation(store_project):
    store, project = store_project
    (project / "src/pausing_xor.py").write_text(
        """
import time
from automl import runtime
from examples.xor.components.learning import MiniBatch as MiniBatchUpdates
from examples.xor.store_components.learning import MiniBatch

class PausedUpdates(MiniBatchUpdates):
    def update_round(self, model, transform, version, features, labels, ids, rng, round_number, record_batch):
        loss = super().update_round(model, transform, version, features, labels, ids, rng, round_number, record_batch)
        if round_number == 2:
            runtime.record_log("round-two", b"")
            deadline = time.monotonic() + 25
            while not runtime.stop_requested() and time.monotonic() < deadline:
                time.sleep(0.01)
        return loss

class PausedTrainer(MiniBatch):
    algorithm = PausedUpdates
""",
        encoding="utf-8",
    )
    config = _config()
    trainer = _component(config, "trainer")
    original_class = trainer["class_name"]
    trainer["class_name"] = "pausing_xor.PausedTrainer"
    trainer["settings"].update(rounds=4, save_every=4)
    run_id = _start(store, project, config)
    deadline = time.monotonic() + 30
    try:
        while not any(row["name"] == "round-two" for row in _read(store, "logs", run_id=run_id)["logs"]):
            assert time.monotonic() < deadline, "XOR trainer did not reach the controlled stop boundary"
            time.sleep(0.05)
    finally:
        store.stop(request_id=uuid4().hex, run_id=run_id)
    status = _wait(store, run_id, "interrupted")
    assert [(stage["kind"], stage["state"]) for stage in status["stages"]] == [
        ("train", "interrupted"), ("evaluate", "skipped"),
    ]
    point, = _read(store, "checkpoints", run_id=run_id)["checkpoints"]
    saved, state = _checkpoint(store, point["checkpoint_id"])
    assert saved["ordinal"] == state["training"]["rounds"] == 2
    _assert_extent(saved, 8)
    assert not _read(store, "evaluations", run_id=run_id)["evaluations"]

    trainer["class_name"] = original_class
    continued = _start(store, project, config, origin_run_id=run_id, link_kind="continuation",
                       link_checkpoint_id=point["checkpoint_id"])
    _wait(store, continued)
    assert _last_point(store, continued)["ordinal"] == 4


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
    names = ["model"] if partial else []
    child = _start(store, project, config, link_kind="initialization", link_checkpoint_id=source["checkpoint_id"],
                   initial_components=names)
    _wait(store, child)
    run = _read(store, "run", run_id=child)
    assert run["origin_run_id"] == original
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


def test_csv_product_target_quickly_reaches_accuracy_and_evaluates_the_same_version(store_project):
    store, project = store_project
    config = _config("product_target.yaml")
    data = _component(config, "dataset")["settings"]
    data["sha256"] = sha256((project / data["path"]).read_bytes()).hexdigest()
    run_id = _start(store, project, config)
    _wait(store, run_id)
    point = _last_point(store, run_id)
    assert point["ordinal"] == 1
    validation = _evaluation(store, run_id, 1)["aggregates"][0]["value"]
    assert (validation["count"], validation["accuracy"]) == (96, 1.0)

    score = _config("evaluate.yaml")
    score["components"].remove(_component(score, "model"))
    score["components"].append(_component(config, "model"))
    target = {"input_kind": "checkpoint", "input_checkpoint_id": point["checkpoint_id"]}
    evaluated = _start(store, project, score, evaluation_input=target)
    _wait(store, evaluated)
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
