"""Exercise the public Store contract with small external IDX files."""

import json
import math
import shutil
import time
from collections import Counter
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
import yaml

from automl.experiment import Error, Store, load_start_config
from automl.experiment.database import Database
from automl.experiment.manager import shutdown
from automl.experiment.state import decode_states
from examples.mnist.gan.model import Discriminator, Generator
from examples.mnist.prepare import CORPUS_PATH, deployed_files, setup_data


CONFIGS = Path("configs/examples/mnist")


def _configuration(project, relative, **adjustments):
    args = load_start_config(project / CONFIGS / relative)
    adjustments.setdefault("dataset", {}).setdefault("validation_size", 4)
    for component in args["components"]:
        component.setdefault("settings", {}).update(adjustments.get(component["name"], {}))
    return args


def _start(store, project, args, **kwargs):
    return store.start(request_id=uuid4().hex, project_root=project, **args, **kwargs).payload["run_id"]


def _wait(store, run, expected="succeeded"):
    status = store.wait(request_id=uuid4().hex, run_id=run, timeout=60).payload
    assert status["state"] == expected, status
    return status


def _resource(store, record, **fields):
    return store.read(request_id=uuid4().hex, record=record, **fields)


def _read(store, record, **fields):
    return _resource(store, record, **fields).payload


def _evaluations(store, run):
    rows = _read(store, "evaluations", run_id=run)["evaluations"]
    return [_read(store, "evaluation", evaluation_id=row["evaluation_id"]) for row in rows]


def _checkpoint_state(store, checkpoint):
    result = _resource(store, "checkpoint", checkpoint_id=checkpoint["checkpoint_id"])
    return decode_states(result.blobs[result.payload["state_digest"]])


def _model_parameters(state, name):
    with np.load(BytesIO(state["models"][name]), allow_pickle=False) as arrays:
        return dict(arrays)


def _use_counting_transform(project, *configs):
    (project / "src/counting_mnist.py").write_text(
        """
from automl.transform import TransformResult
from examples.mnist.classifier.model import FlattenImages


class CountingFlip(FlattenImages):
    stateful = True

    def __init__(self, settings):
        self.count = 0

    def export_state(self):
        return {"count": self.count}

    def import_state(self, state):
        if type(state.get("count")) is not int or state["count"] < 0:
            raise ValueError("expected a nonnegative transform counter")
        self.count = state["count"]

    def apply(self, data, *, reproduction=None):
        if reproduction is None:
            self.count += 1
            reproduction = {"count": self.count, "sign": (-1) ** self.count}
        features = super().apply(data).data
        return TransformResult(features * reproduction["sign"], reproduction)
""",
        encoding="utf-8",
    )
    for args in configs:
        transform = next(part for part in args["components"] if part["name"] == "transform")
        transform["class_name"] = "counting_mnist.CountingFlip"


def _usage(store, run):
    return _read(store, "usages", run_id=run)["usages"]


def _input(kind, **values):
    return {
        "input_kind": kind, "input_checkpoint_id": None, "input_version_id": None,
        "input_measurement_evaluation_id": None, "input_measurement_version_id": None,
        "input_measurement_sample_id": None, **values,
    }


def test_classifier_checkpoint_matches_cross_entropy_for_saturated_target(mnist_store, mnist_project):
    (mnist_project / "src/saturated.py").write_text(
        """
from examples.mnist.classifier.store_components import StoreSoftmaxClassifier


class SaturatedClassifier(StoreSoftmaxClassifier):
    def __init__(self, settings):
        super().__init__(settings)
        self.parameters["weight"].fill(0)
        self.parameters["bias"][0] = 20
""",
        encoding="utf-8",
    )
    rate = 1e7
    args = _configuration(mnist_project, "classifier/train.yaml",
                          trainer={"epochs": 1, "limit": 1, "batch_size": 1, "learning_rate": rate})
    model = next(part for part in args["components"] if part["name"] == "model")
    model["class_name"] = "saturated.SaturatedClassifier"
    run = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, run)
    _, checkpoint = _read(mnist_store, "checkpoints", run_id=run)["checkpoints"]
    saved = _model_parameters(_checkpoint_state(mnist_store, checkpoint), "model")
    log = next(row for row in _read(mnist_store, "logs", run_id=run)["logs"] if row["name"] == "training/epoch/1")
    payload = _resource(mnist_store, "log", log_id=log["log_id"])
    loss = json.loads(payload.blobs[log["digest"]])["loss"]
    other_mass = 9 * math.exp(-20)
    actual = [saved["bias"][0], *saved["bias"][1:], loss]
    expected = [20 + rate * other_mass / (1 + other_mass),
                *([-rate * math.exp(-20) / (1 + other_mass)] * 9), math.log1p(other_mass)]
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-6)


@pytest.mark.parametrize(("config", "settings", "initial_progress"), [
    pytest.param(
        "classifier/train.yaml", {"trainer": {"epochs": 1, "limit": 1, "batch_size": 1, "learning_rate": 1e100}},
        {"epoch": 0}, id="softmax",
    ),
    pytest.param(
        "classifier/mlp.yaml", {"trainer": {"epochs": 1, "limit": 1, "batch_size": 1, "learning_rate": 1e100}},
        {"epoch": 0}, id="mlp",
    ),
    pytest.param(
        "gan/train.yaml", {"trainer": {"steps": 1, "train_limit": 1, "batch_size": 1, "rate": 1e22},
                           "generator": {"latent_dim": 1}},
        {"step": 0}, id="gan",
    ),
])
def test_mnist_does_not_record_usage_for_nonfinite_updates(mnist_store, mnist_project, config, settings, initial_progress):
    args = _configuration(mnist_project, config, **settings)
    run_id = _start(mnist_store, mnist_project, args)
    status = _wait(mnist_store, run_id, expected="failed")

    reader = Store(mnist_project / "data/mock/store", read_only=True)
    assert reader.read(record="usages", run_id=run_id).payload["usages"] == []
    point, = reader.read(record="checkpoints", run_id=run_id).payload["checkpoints"]
    assert point["progress"] == initial_progress and point["state_digest"] is not None
    checkpoint = reader.read(record="checkpoint", checkpoint_id=point["checkpoint_id"])
    initial = decode_states(checkpoint.blobs[point["state_digest"]])
    for name in initial["models"]:
        assert all(np.isfinite(value).all() for value in _model_parameters(initial, name).values())
    logs = reader.read(record="logs", run_id=run_id).payload["logs"]
    assert all(not row["name"].startswith("training/") for row in logs)
    assert "non-finite updated parameter" in status["stages"][0]["reason"]


def test_classifier_checks_registered_sample_splits_when_replaying_idx(mnist_store, mnist_project):
    (mnist_project / "src/wrong_split.py").write_text(
        """
from types import SimpleNamespace
from examples.mnist.store_components import StoreMnistDataset


class WrongSplitDataset(StoreMnistDataset):
    @staticmethod
    def _register(dataset, validation_size):
        partitions = dataset.partitions.copy()
        partitions["train"], partitions["validation"] = partitions["validation"], partitions["train"]
        fixtures = SimpleNamespace(files=dataset.files, partitions=partitions)
        return StoreMnistDataset._register(fixtures, validation_size)
""",
        encoding="utf-8",
    )
    args = _configuration(mnist_project, "classifier/train.yaml", trainer={"epochs": 1, "limit": 1})
    args["plan"] = "train"
    dataset = next(part for part in args["components"] if part["name"] == "dataset")
    dataset["class_name"] = "wrong_split.WrongSplitDataset"
    next(part for part in args["components"] if part["name"] == "trainer")["settings"].pop("final_evaluators")
    origin = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, origin)
    _, checkpoint = _read(mnist_store, "checkpoints", run_id=origin)["checkpoints"]
    version_id = _checkpoint_state(mnist_store, checkpoint)["training"]["dataset_version"]
    sample = _read(mnist_store, "sample", version_id=version_id, sample_id="train/20")
    assert sample["split"] == "train"

    scoring = _configuration(mnist_project, "classifier/evaluate.yaml", evaluator={"split": "validation", "limit": 1})
    run = _start(mnist_store, mnist_project, scoring,
                 evaluation_input=_input("checkpoint", input_checkpoint_id=checkpoint["checkpoint_id"]))
    _wait(mnist_store, run, "failed")
    evaluation, = _evaluations(mnist_store, run)
    assert evaluation["input_checkpoint_id"] == checkpoint["checkpoint_id"]
    assert evaluation["measurements"] == evaluation["aggregates"] == []
    log = next(row for row in _read(mnist_store, "logs", run_id=run)["logs"] if row["name"] == "stderr")
    result = _resource(mnist_store, "log", log_id=log["log_id"])
    assert b"disagrees with IDX version" in result.blobs[log["digest"]]


def test_classifier_rejects_checkpoints_without_a_dataset_version(mnist_store, mnist_project):
    (mnist_project / "src/unpinned_mnist.py").write_text(
        """
from automl import runtime
from automl.experiment.state import encode_states


class UnpinnedTrainer:
    def __init__(self, settings):
        pass

    def run(self, components):
        progress = {"epoch": 0}
        models = {"model": components["model"].state_dict()}
        training = {"pending_validation": False, "dataset_version": None}
        runtime.record_checkpoint(0, progress, encode_states(models, training, progress), [])
""",
        encoding="utf-8",
    )
    origin_args = _configuration(mnist_project, "classifier/train.yaml")
    origin_args["plan"] = "train"
    trainer = next(part for part in origin_args["components"] if part["name"] == "trainer")
    trainer.update(class_name="unpinned_mnist.UnpinnedTrainer", settings={})
    origin = _start(mnist_store, mnist_project, origin_args)
    _wait(mnist_store, origin)
    checkpoint, = _read(mnist_store, "checkpoints", run_id=origin)["checkpoints"]
    point = checkpoint["checkpoint_id"]

    scoring = _configuration(mnist_project, "classifier/evaluate.yaml")
    evaluated = _start(mnist_store, mnist_project, scoring,
                       evaluation_input=_input("checkpoint", input_checkpoint_id=point))
    _wait(mnist_store, evaluated, "failed")
    evaluation, = _evaluations(mnist_store, evaluated)
    assert evaluation["input_checkpoint_id"] == point
    assert evaluation["measurements"] == []

    training = _configuration(mnist_project, "classifier/train.yaml", trainer={"epochs": 1})
    continued = _start(mnist_store, mnist_project, training, origin_run_id=origin, link_kind="continuation",
                       link_checkpoint_id=point)
    _wait(mnist_store, continued, "failed")
    assert _usage(mnist_store, continued) == []
    for run in (evaluated, continued):
        log = next(row for row in _read(mnist_store, "logs", run_id=run)["logs"] if row["name"] == "stderr")
        result = _resource(mnist_store, "log", log_id=log["log_id"])
        assert b"MNIST checkpoint requires a data version" in result.blobs[log["digest"]]


@pytest.mark.parametrize("config", ["train", "mlp"])
def test_classifier_measures_and_selects_from_frozen_epochs(mnist_store, mnist_project, config):
    args = _configuration(mnist_project, f"classifier/{config}.yaml", trainer={"epochs": 2, "limit": 9, "batch_size": 4},
                          validation={"limit": 4}, evaluator={"limit": 5})
    run = _start(mnist_store, mnist_project, args)
    status = _wait(mnist_store, run)
    assert status["stages"] == [{"kind": "train", "state": "succeeded"}, {"kind": "evaluate", "state": "succeeded"}]
    checkpoints = _read(mnist_store, "checkpoints", run_id=run)["checkpoints"]
    assert [row["progress"] for row in checkpoints] == [{"epoch": 0}, {"epoch": 1}, {"epoch": 2}]
    for epoch, point in enumerate(checkpoints):
        checkpoint = _read(mnist_store, "checkpoint", checkpoint_id=point["checkpoint_id"])
        assert [row["end_position"] for row in checkpoint["checkpoint_extents"]] == ([epoch * 9] if epoch else [])

    usage = _usage(mnist_store, run)
    for epoch in (1, 2):
        rows = [row for row in usage if row["conditions"]["epoch"] == epoch]
        assert Counter(row["conditions"]["batch"] for row in rows) == {1: 4, 2: 4, 3: 1}
        assert {row["sample_id"] for row in rows} == {f"train/{index}" for index in range(9)}
        assert all(row["conditions"]["transform"] == {"component": "transform", "reproduction": {}} for row in rows)
    assert [row["position"] for row in usage] == list(range(1, 19))

    first, second, test = _evaluations(mnist_store, run)
    ranked = []
    for point, validation in zip(checkpoints[1:], (first, second), strict=True):
        assert point["checkpoint_id"] == validation["input_checkpoint_id"]
        assert [row["sample_id"] for row in validation["measurements"]] == [f"train/{idx}" for idx in range(20, 24)]
        ranked.append((validation["aggregates"][0]["value"]["value"], point["checkpoint_id"]))
    assert test["input_checkpoint_id"] == max(ranked, key=lambda row: row[0])[1]
    assert test["aggregates"][0]["value"]["split"] == "test"
    assert len(test["measurements"]) == 5

    saved = _resource(mnist_store, "evaluation_blob", evaluation_id=test["evaluation_id"], name="predictions.json")
    content = saved.blobs[saved.payload["digest"]]
    assert json.loads(content) == {row["sample_id"]: row["value"]["prediction"] for row in test["measurements"]}
    version = _read(mnist_store, "version", version_id=test["measurements"][0]["version_id"])
    assert version["kind"] == "recipe"
    assert version["recipe"]["validation_size"] == 4
    assert version["recipe"]["rule"] == "mnist-idx-v1"
    assert version["criteria"]["comparison"] == "sha256"
    assert version["version_inputs"][0]["corpus_id"] == "mnist"
    assert set(version["criteria"]["idx_files"]) == {"train_images", "train_labels", "test_images", "test_labels"}
    assert len(version["samples"]) == 32
    assert all(row["digest"] is None and row["sample_inputs"][0]["external_sample_id"] == row["sample_id"]
               for row in version["samples"])

    options = _configuration(mnist_project, "classifier/evaluate.yaml", evaluator={"limit": 5})
    prediction = {"component_name": "dataset", "version_id": "digits", "sample_id": "file", "split": "test",
                  "content": content}
    scored = _start(mnist_store, mnist_project, options, prediction=prediction)
    _wait(mnist_store, scored)
    rescored, = _evaluations(mnist_store, scored)
    assert rescored["input_kind"] == "prediction" and rescored["input_version_id"] == "digits"
    assert rescored["aggregates"][0]["value"] == test["aggregates"][0]["value"]
    assert [row["value"] for row in rescored["measurements"]] == [
        {key: value for key, value in row["value"].items() if key != "transform"}
        for row in test["measurements"]
    ]

    source = _input("evaluation_blob", input_blob_evaluation_id=test["evaluation_id"],
                    input_blob_name="predictions.json")
    reused = _start(mnist_store, mnist_project, options, evaluation_input=source)
    _wait(mnist_store, reused)
    result, = _evaluations(mnist_store, reused)
    assert {field: result[field] for field in source} == source
    assert result["aggregates"][0]["value"] == rescored["aggregates"][0]["value"]
    assert [row["value"] for row in result["measurements"]] == [row["value"] for row in rescored["measurements"]]


@pytest.mark.parametrize(("content", "confirmed", "reason"), [
    (b'{"test/0":7,"test/1":1}', ["test/0", "test/1"], "no prediction for MNIST sample 'test/2'"),
    (b'{"test/0":0,"test/1":10}', [], "invalid digit prediction"),
    (b'{"test/0":0,"test/0":1}', [], "duplicate prediction"),
])
def test_invalid_prediction_preserves_only_confirmed_measurements(mnist_store, mnist_project, content, confirmed, reason):
    options = _configuration(mnist_project, "classifier/evaluate.yaml")
    run = _start(mnist_store, mnist_project, options, prediction={
        "component_name": "dataset", "version_id": "bad-digits", "sample_id": "file", "split": "test",
        "content": content,
    })
    status = _wait(mnist_store, run, "failed")
    assert reason in status["stages"][0]["reason"]
    evaluation, = _evaluations(mnist_store, run)
    assert [row["sample_id"] for row in evaluation["measurements"]] == confirmed
    assert evaluation["aggregates"] == evaluation["evaluation_blobs"] == []


def test_classifier_resumes_interrupted_validation_with_its_transform_state(mnist_store, mnist_project):
    args = _configuration(mnist_project, "classifier/train.yaml", trainer={"epochs": 2, "limit": 6, "batch_size": 6},
                          validation={"limit": 3}, evaluator={"limit": 5})
    _use_counting_transform(mnist_project, args)
    reference = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, reference)
    pause_module = mnist_project / "src/pause_validation.py"
    pause_module.write_text(
        """
import time

from automl import runtime
from examples.mnist.classifier.store_components import StoreAccuracy


class PauseValidation(StoreAccuracy):
    def measure(self, evaluation_id, version_id, dataset, model, transform):
        transform.apply([next(dataset.iter_samples(split=self.split)).data])
        runtime.record_log("validation-ready", b"ready")
        while not runtime.stop_requested():
            time.sleep(0.01)
        raise runtime.Interrupted("stopped during validation")
""",
        encoding="utf-8",
    )
    paused_args = {**args, "components": [
        {**part, "class_name": "pause_validation.PauseValidation"} if part["name"] == "validation" else part
        for part in args["components"]
    ]}
    paused = _start(mnist_store, mnist_project, paused_args)
    observed = Store(mnist_project / "data/mock/store", read_only=True)
    deadline = time.monotonic() + 30
    try:
        while True:
            logs = observed.read(record="logs", run_id=paused).payload["logs"]
            if any(row["name"] == "validation-ready" for row in logs):
                break
            assert observed.status(run_id=paused).payload["state"] in {"accepted", "running"}
            assert time.monotonic() < deadline
            time.sleep(0.02)
    finally:
        mnist_store.stop(request_id=uuid4().hex, run_id=paused)
        status = _wait(mnist_store, paused, "interrupted")
    assert [(row["kind"], row["state"]) for row in status["stages"]] == [
        ("train", "interrupted"), ("evaluate", "skipped"),
    ]
    _, pending = _read(mnist_store, "checkpoints", run_id=paused)["checkpoints"]
    assert pending["progress"] == {"epoch": 1}
    initial = _checkpoint_state(mnist_store, pending)
    assert initial["training"]["transform_states"] == {"transform": {"count": 1}}

    resumed = _start(mnist_store, mnist_project, args, origin_run_id=paused, link_kind="continuation",
                     link_checkpoint_id=pending["checkpoint_id"])
    _wait(mnist_store, resumed)
    after = _read(mnist_store, "checkpoints", run_id=resumed)["checkpoints"]
    before = _read(mnist_store, "checkpoints", run_id=reference)["checkpoints"]
    assert [point["state_digest"] for point in after] == [point["state_digest"] for point in before[1:]]
    assert [row["position"] for row in _usage(mnist_store, resumed)] == list(range(1, 7))

    def samples(run):
        return [(row["sample_id"], row["version_id"], row["conditions"]) for row in _usage(mnist_store, run)]

    assert samples(paused) + samples(resumed) == samples(reference)
    assert [row["progress"]["epoch"] for row in after] == [1, 2]
    assert _checkpoint_state(mnist_store, after[-1])["training"]["transform_states"] == {"transform": {"count": 2}}
    resumed_validation, _, _ = _evaluations(mnist_store, resumed)
    reference_validation, _, _ = _evaluations(mnist_store, reference)
    assert [row["value"] for row in resumed_validation["measurements"]] == [
        row["value"] for row in reference_validation["measurements"]
    ]

    rate = 0.03125
    changed_args = _configuration(
        mnist_project, "classifier/train.yaml", trainer={
            "epochs": 2, "limit": 6, "batch_size": 6, "transform_state": "fresh", "learning_rate": rate,
        }, validation={"limit": 3, "transform_state": "fresh"}, evaluator={"limit": 5},
    )
    _use_counting_transform(mnist_project, changed_args)
    changed = _start(mnist_store, mnist_project, changed_args, origin_run_id=paused,
                     link_kind="continuation", link_checkpoint_id=pending["checkpoint_id"])
    _wait(mnist_store, changed)
    rows = _usage(mnist_store, changed)
    assert all(row["conditions"]["transform"]["reproduction"] == {"count": 1, "sign": -1} for row in rows)
    _, validation, _ = _evaluations(mnist_store, changed)
    assert [row["value"]["transform"]["reproduction"]["count"] for row in validation["measurements"]] == [1, 2, 3]
    original = _model_parameters(initial, "model")
    labels = np.array([int(row["sample_id"].split("/")[1]) % 10 for row in rows])
    features = np.repeat((-labels * 25 / 255)[:, None], 784, axis=1)
    logits = features @ original["weight"] + original["bias"]
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    delta = (probabilities - np.eye(10)[labels]) / len(labels)
    expected = {
        "weight": original["weight"] - rate * (features.T @ delta),
        "bias": original["bias"] - rate * delta.sum(axis=0),
    }
    *_, final = _read(mnist_store, "checkpoints", run_id=changed)["checkpoints"]
    actual = _model_parameters(_checkpoint_state(mnist_store, final), "model")
    for name in expected:
        assert np.isfinite(actual[name]).all() and np.isfinite(expected[name]).all()
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=2e-7)


def test_classifier_evaluates_stateful_transform_from_checkpoint_or_fresh(mnist_store, mnist_project):
    args = _configuration(mnist_project, "classifier/train.yaml",
                          trainer={"epochs": 1, "limit": 3, "batch_size": 3}, validation={"limit": 4})
    evaluate = _configuration(mnist_project, "classifier/evaluate.yaml", evaluator={
        "limit": 4, "split": "validation", "save_predictions": False,
    })
    _use_counting_transform(mnist_project, args, evaluate)
    trained = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, trained)
    validation, _ = _evaluations(mnist_store, trained)
    point = validation["input_checkpoint_id"]
    reader = Store(mnist_project / "data/mock/store", read_only=True)
    saved = reader.read(record="checkpoint", checkpoint_id=point)
    state = decode_states(saved.blobs[saved.payload["state_digest"]])
    parameters = _model_parameters(state, "model")
    assert state["training"]["transform_states"] == {"transform": {"count": 1}}

    predictions = {}
    for mode, initial_count in (("checkpoint", 1), ("fresh", 0)):
        evaluator = next(part for part in evaluate["components"] if part["name"] == "evaluator")
        evaluator["settings"]["transform_state"] = mode
        run = _start(mnist_store, mnist_project, evaluate, evaluation_input=_input(
            "checkpoint", input_checkpoint_id=point,
        ))
        _wait(mnist_store, run)
        evaluation, = reader.read(record="evaluations", run_id=run).payload["evaluations"]
        detail = reader.read(record="evaluation", evaluation_id=evaluation["evaluation_id"]).payload
        assert detail["input_checkpoint_id"] == point
        if mode == "checkpoint":
            assert [row["value"] for row in detail["measurements"]] == [
                row["value"] for row in validation["measurements"]
            ]
        values = []
        for position, measurement in enumerate(detail["measurements"], 1):
            value = measurement["value"]
            label = int(measurement["sample_id"].split("/")[1]) % 10
            count = position + initial_count
            sign = (-1) ** count
            assert value["transform"] == {
                "component": "transform", "position": position, "reproduction": {"count": count, "sign": sign},
            }
            pixels = np.full(784, sign * label * 25 / 255, dtype=np.float64)
            logits = pixels @ parameters["weight"] + parameters["bias"]
            assert np.isfinite(logits).all()
            expected = np.argmax(logits)
            assert value["prediction"] == expected and value["correct"] == (expected == label)
            values.append(value["prediction"])
        predictions[mode] = values
    assert predictions["checkpoint"] != predictions["fresh"]


def test_classifier_keeps_confirmed_measurement_when_finite_inputs_overflow(mnist_store, mnist_project):
    (mnist_project / "src/overflow_mnist.py").write_text(
        """
import numpy as np

from automl.transform import TransformResult
from examples.mnist.classifier.store_components import StoreFlattenImages, StoreSoftmaxClassifier


class LargeWeights(StoreSoftmaxClassifier):
    def __init__(self, settings):
        super().__init__(settings)
        self.parameters["weight"].fill(2)


class ExtremePixels(StoreFlattenImages):
    def apply(self, data, *, reproduction=None):
        features = super().apply(data, reproduction=reproduction)
        values = np.where(features.data == 0, np.float32(0), np.finfo(np.float32).max)
        return TransformResult(values, features.reproduction)
""",
        encoding="utf-8",
    )
    train = _configuration(mnist_project, "classifier/train.yaml", trainer={"epochs": 1, "limit": 3})
    next(part for part in train["components"] if part["name"] == "model")["class_name"] = "overflow_mnist.LargeWeights"
    run = _start(mnist_store, mnist_project, train)
    _wait(mnist_store, run)
    initial, _ = _read(mnist_store, "checkpoints", run_id=run)["checkpoints"]
    evaluate = _configuration(mnist_project, "classifier/evaluate.yaml", evaluator={"limit": 2})
    transform = next(part for part in evaluate["components"] if part["name"] == "transform")
    transform["class_name"] = "overflow_mnist.ExtremePixels"
    evaluated = _start(mnist_store, mnist_project, evaluate, evaluation_input=_input(
        "checkpoint", input_checkpoint_id=initial["checkpoint_id"],
    ))
    status = _wait(mnist_store, evaluated, "failed")
    assert "non-finite affine output" in status["stages"][0]["reason"]
    measured, = _evaluations(mnist_store, evaluated)
    assert [row["sample_id"] for row in measured["measurements"]] == ["test/0"]
    assert measured["aggregates"] == measured["evaluation_blobs"] == []


def test_copy_and_reevaluate_mnist_with_the_recorded_external_version(mnist_store, mnist_project, tmp_path, request):
    (mnist_project / ".env").write_text("MNIST_TEST_IMAGES=/machine/private/path\n")
    args = _configuration(mnist_project, "classifier/train.yaml", trainer={"epochs": 1, "limit": 4, "batch_size": 2},
                          validation={"limit": 3}, evaluator={"limit": 5})
    run = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, run)
    result = _resource(mnist_store, "run", run_id=run)
    with ZipFile(BytesIO(result.blobs[result.payload["source_digest"]])) as archive:
        assert "src/examples/mnist/store_components.py" in archive.namelist()
        assert not any(name.startswith("data/") or name.endswith(".env") for name in archive.namelist())

    clone = tmp_path / "clone"
    shutil.copytree(mnist_project / "src", clone / "src")
    shutil.copytree(mnist_project / "configs", clone / "configs")
    original_root = mnist_project / "data/mock/store"
    copied_root = clone / "data/mock/store"
    copied_root.mkdir(parents=True)
    original = Database(original_root)
    original.quiesce()
    shutil.copyfile(original.path, copied_root / original.path.name)
    shutil.copytree(original_root / "blobs", copied_root / "blobs")
    request.addfinalizer(lambda: shutdown(copied_root))
    restored = Store(copied_root)
    assert _read(restored, "run", run_id=run) == result.payload

    _, test = _evaluations(restored, run)
    evaluation_input = _input("checkpoint", input_checkpoint_id=test["input_checkpoint_id"])
    evaluation = _configuration(clone, "classifier/evaluate.yaml", evaluator={"limit": 5})
    with pytest.raises(Error, match="data/mnist"):
        _start(restored, clone, evaluation, evaluation_input=evaluation_input)
    relocated = {}
    for role, file in deployed_files(mnist_project).items():
        copy = tmp_path / "relocated" / role / "data.idx"
        copy.parent.mkdir(parents=True)
        file.rename(copy)
        relocated[role] = copy
    setup_data(clone, relocated)
    assert (clone / CORPUS_PATH).is_symlink()
    mount = clone / "data/relocated-mnist"
    mount.symlink_to((clone / CORPUS_PATH).resolve(strict=True), target_is_directory=True)
    evaluation["external_corpora"] = [{"corpus_id": "mnist", "path": "data/relocated-mnist"}]
    after = _start(restored, clone, evaluation, evaluation_input=evaluation_input)
    _wait(restored, after)
    measured, = _evaluations(restored, after)
    assert measured["input_checkpoint_id"] == test["input_checkpoint_id"]
    assert [row["value"] for row in measured["measurements"]] == [row["value"] for row in test["measurements"]]

    mislabeled = {**evaluation, "external_corpora": [{"corpus_id": "other", "path": str(CORPUS_PATH)}]}
    undeclared = _start(restored, clone, mislabeled, evaluation_input=evaluation_input)
    status = _wait(restored, undeclared, "failed")
    assert "must declare corpus 'mnist'" in status["stages"][0]["reason"]

    with relocated["test_images"].open("r+b") as stream:
        stream.seek(-1, 2)
        pixel = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([pixel ^ 1]))
    changed = _start(restored, clone, evaluation, evaluation_input=evaluation_input)
    status = _wait(restored, changed, "failed")
    assert status["stages"][0]["reason"] == "MNIST IDX checksum mismatch: test_images"


def _gan(project, **overrides):
    options = {
        "trainer": {"steps": 5, "save_every": 3, "batch_size": 3, "train_limit": 2},
        "validation": {"count": 3},
        "evaluator": {"count": 4},
    }
    for name, update in overrides.items():
        options.setdefault(name, {}).update(update)
    return _configuration(project, "gan/train.yaml", **options)


def test_gan_keeps_repeated_draws_and_restores_model_weights_and_rng(mnist_store, mnist_project):
    args = _gan(mnist_project)
    trained = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, trained)
    initial, first, last = _read(mnist_store, "checkpoints", run_id=trained)["checkpoints"]
    assert [point["progress"] for point in (initial, first, last)] == [{"step": 0}, {"step": 3}, {"step": 5}]
    usage = _usage(mnist_store, trained)
    assert [row["conditions"]["step"] for row in usage] == [i for i in range(1, 6) for _ in range(3)]
    assert all(len({row["sample_id"] for row in usage[offset:offset + 3]}) < 3 for offset in range(0, 15, 3))

    resumed = _start(mnist_store, mnist_project, args, origin_run_id=trained, link_kind="continuation",
                     link_checkpoint_id=first["checkpoint_id"])
    _wait(mnist_store, resumed)
    repeated, = _read(mnist_store, "checkpoints", run_id=resumed)["checkpoints"]
    assert repeated["state_digest"] == last["state_digest"]
    assert [row["position"] for row in _usage(mnist_store, resumed)] == list(range(1, 7))
    fields = ("version_id", "sample_id", "conditions")
    assert [tuple(row[key] for key in fields) for row in _usage(mnist_store, resumed)] == [
        tuple(row[key] for key in fields) for row in usage[9:]
    ]
    validation, test = _evaluations(mnist_store, trained)
    assert validation["input_checkpoint_id"] == test["input_checkpoint_id"] == last["checkpoint_id"]
    _, repeated_test = _evaluations(mnist_store, resumed)
    assert repeated_test["evaluation_blobs"][0]["digest"] == test["evaluation_blobs"][0]["digest"]

    model_state = _checkpoint_state(mnist_store, last)["models"]
    generator, discriminator = Generator(), Discriminator()
    generator.load_state_dict(model_state["generator"])
    discriminator.load_state_dict(model_state["discriminator"])
    images, fake, losses = [], [], []
    rng = np.random.default_rng(12)
    grid = _resource(mnist_store, "evaluation_blob", evaluation_id=test["evaluation_id"], name="generated.pgm")
    magic, shape, depth, payload = grid.blobs[grid.payload["digest"]].split(b"\n", 3)
    assert (magic, shape, depth) == (b"P5", b"56 56", b"255")
    tiles = np.frombuffer(payload, dtype=np.uint8).reshape(2, 28, 2, 28).transpose(0, 2, 1, 3).reshape(4, 28, 28)
    for index, row in enumerate(test["measurements"]):
        image = np.full((1, 784), index * 25 / 255, dtype=np.float32)
        generated = generator.generate(rng.standard_normal((1, generator.latent_dim), dtype=np.float32))
        assert np.isfinite(generated).all()
        expected = np.rint(generated.reshape(28, 28) * 255).astype(np.uint8)
        np.testing.assert_array_equal(tiles[index], expected)
        images.append(image.reshape(28, 28))
        fake.append(expected / 255)
        value = row["value"]
        assert (value["generation_index"], value["generation_seed"]) == (index, 12)
        logits = discriminator.logits(image).item(), discriminator.logits(generated).item()
        saved_logits = value["real_logit"], value["generated_logit"]
        assert np.isfinite(logits).all() and np.isfinite(saved_logits).all()
        assert saved_logits == pytest.approx(logits)
        losses.append((np.logaddexp(0, -logits[0]) + np.logaddexp(0, logits[1])) / 2)
    loss, mae = test["aggregates"]
    actual = loss["value"]["value"], mae["value"]["value"]
    expected = np.mean(losses), np.abs(np.mean(images, axis=0) - np.mean(fake, axis=0)).mean()
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("initialize_discriminator", [False, True])
def test_gan_initialization_restores_each_selected_model_from_its_input(
    mnist_store, mnist_project, initialize_discriminator,
):
    args = _gan(mnist_project)
    trained = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, trained)
    points = _read(mnist_store, "checkpoints", run_id=trained)["checkpoints"]
    source = _checkpoint_state(mnist_store, points[-1])
    inputs = [{"checkpoint_id": points[-1]["checkpoint_id"], "component_name": "generator"}]
    expected_discriminator = Discriminator(seed=8).state_dict()
    if initialize_discriminator:
        second = _start(mnist_store, mnist_project, _gan(mnist_project, discriminator={"seed": 9}))
        _wait(mnist_store, second)
        point = _read(mnist_store, "checkpoints", run_id=second)["checkpoints"][-1]
        inputs.append({"checkpoint_id": point["checkpoint_id"], "component_name": "discriminator"})
        expected_discriminator = _checkpoint_state(mnist_store, point)["models"]["discriminator"]
        assert expected_discriminator != source["models"]["discriminator"]
    seed, rate = 19, .05
    changed = _gan(mnist_project, trainer={"steps": 1, "seed": seed, "rate": rate, "final_evaluators": None},
                   discriminator={"seed": 8})
    changed["plan"] = "train"
    initialized = _start(mnist_store, mnist_project, changed, link_kind="initialization",
                         initialization_inputs=inputs)
    _wait(mnist_store, initialized)
    run = _read(mnist_store, "run", run_id=initialized)
    assert run["origin_run_id"] is None
    assert run["initialization_inputs"] == [
        {"run_id": initialized, **item} for item in sorted(inputs, key=lambda item: item["component_name"])
    ]
    initial, final = _read(mnist_store, "checkpoints", run_id=initialized)["checkpoints"]
    state = _checkpoint_state(mnist_store, initial)
    assert state["progress"] == {"step": 0}
    assert state["models"]["generator"] == source["models"]["generator"]
    assert state["models"]["discriminator"] == expected_discriminator
    rng = np.random.default_rng(seed)
    expected_samples = [f"train/{index}" for index in rng.integers(2, size=3)]
    expected_noise = int(rng.integers(2**63, dtype=np.uint64))
    draws = _usage(mnist_store, initialized)
    assert [row["sample_id"] for row in draws] == expected_samples
    assert [row["conditions"]["noise_seed"] for row in draws] == [expected_noise] * 3
    _assert_gan_update(state, _checkpoint_state(mnist_store, final), draws, rate)


def test_gan_continuation_uses_new_learning_rate_with_retained_draws(mnist_store, mnist_project):
    args = _gan(mnist_project, trainer={"steps": 2, "save_every": 1})
    trained = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, trained)
    _, first, last = _read(mnist_store, "checkpoints", run_id=trained)["checkpoints"]
    rate = 0.125
    changed = _gan(mnist_project, trainer={"steps": 2, "rate": rate, "seed": 99})
    resumed = _start(mnist_store, mnist_project, changed, origin_run_id=trained, link_kind="continuation",
                     link_checkpoint_id=first["checkpoint_id"])
    _wait(mnist_store, resumed)
    final, = _read(mnist_store, "checkpoints", run_id=resumed)["checkpoints"]
    original = _checkpoint_state(mnist_store, first)
    baseline = _checkpoint_state(mnist_store, last)
    actual = _checkpoint_state(mnist_store, final)
    assert actual["training"]["rng"] == baseline["training"]["rng"]
    assert actual["models"] != baseline["models"]

    draws = _usage(mnist_store, resumed)
    assert [(row["sample_id"], row["conditions"]) for row in draws] == [
        (row["sample_id"], row["conditions"]) for row in _usage(mnist_store, trained)[-len(draws):]
    ]
    _assert_gan_update(original, actual, draws, rate)


def _assert_gan_update(before, after, draws, rate):
    images = np.repeat(
        np.array([int(row["sample_id"].split("/")[1]) * 25 / 255 for row in draws])[:, None],
        784,
        axis=1,
    )
    generator = _model_parameters(before, "generator")
    discriminator = _model_parameters(before, "discriminator")
    latent_dim = generator["weight"].shape[0]
    noise = np.random.default_rng(draws[0]["conditions"]["noise_seed"]).standard_normal(
        (len(draws), latent_dim), dtype=np.float32,
    ).astype(np.float64)

    def sigmoid(values):
        return 1 / (1 + np.exp(-values))

    fake = sigmoid(noise @ generator["weight"] + generator["bias"])
    real_delta = (sigmoid(images @ discriminator["weight"] + discriminator["bias"]) - 1) / (2 * len(images))
    fake_delta = sigmoid(fake @ discriminator["weight"] + discriminator["bias"]) / (2 * len(fake))
    discriminator_weight = discriminator["weight"] - rate * (images.T @ real_delta + fake.T @ fake_delta)
    discriminator_bias = discriminator["bias"] - rate * (real_delta.sum(axis=0) + fake_delta.sum(axis=0))
    delta = (sigmoid(fake @ discriminator_weight + discriminator_bias) - 1) / len(fake)
    generator_delta = (delta @ discriminator_weight.T) * fake * (1 - fake)
    for name, expected_weight, expected_bias in (
        ("discriminator", discriminator_weight, discriminator_bias),
        ("generator", generator["weight"] - rate * (noise.T @ generator_delta),
         generator["bias"] - rate * generator_delta.sum(axis=0)),
    ):
        parameters = _model_parameters(after, name)
        for observed, expected in ((parameters["weight"], expected_weight), (parameters["bias"], expected_bias)):
            assert np.isfinite(observed).all() and np.isfinite(expected).all()
            np.testing.assert_allclose(observed, expected, rtol=0, atol=2e-7)


def test_gan_rejects_out_of_range_generated_pixels_before_measuring(mnist_store, mnist_project):
    args = _gan(mnist_project, trainer={"steps": 1, "final_evaluators": None})
    args["plan"] = "train"
    trained = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, trained)
    reader = Store(mnist_project / "data/mock/store", read_only=True)
    checkpoint = _read(reader, "checkpoints", run_id=trained)["checkpoints"][-1]
    (mnist_project / "src/bad_gan_images.py").write_text(
        """
from examples.mnist.gan.store_components import StoreGenerator


class BadSecondImage(StoreGenerator):
    seen = 0

    def generate(self, noise):
        image = super().generate(noise)
        self.seen += 1
        if self.seen == 2:
            image.fill(2)
        return image
""",
        encoding="utf-8",
    )
    args = _configuration(mnist_project, "gan/evaluate.yaml", evaluator={"count": 2})
    generator = next(part for part in args["components"] if part["name"] == "generator")
    generator["class_name"] = "bad_gan_images.BadSecondImage"
    run = _start(mnist_store, mnist_project, args, evaluation_input=_input(
        "checkpoint", input_checkpoint_id=checkpoint["checkpoint_id"],
    ))
    status = _wait(mnist_store, run, "failed")
    reason = "GAN generated pixels must be finite and within [0, 1]"
    assert status["stages"] == [{"kind": "evaluate", "state": "failed", "reason": reason}]
    evaluation, = _evaluations(reader, run)
    assert evaluation["input_checkpoint_id"] == checkpoint["checkpoint_id"]
    measurement, = evaluation["measurements"]
    assert measurement["sample_id"] == "test/0"
    assert np.isfinite(measurement["value"]["loss"])
    assert evaluation["evaluation_blobs"] == []
    assert evaluation["aggregates"] == []
    call, = _read(reader, "evaluation_calls", run_id=run)["evaluation_calls"]
    assert call["evaluation_call_id"] == measurement["evaluation_call_id"]
    assert call["outcome"] == "raised"
    assert call["exception_message"] == reason


@pytest.mark.parametrize(("problem", "reason"), [
    ("version", "MNIST checkpoint requires a data version"),
    ("rng", "invalid random generator state in GAN checkpoint"),
])
def test_gan_checks_state_used_on_continuation(mnist_store, mnist_project, problem, reason):
    (mnist_project / "src/bad_gan_state.py").write_text(
        """
import numpy as np

from automl import runtime
from automl.experiment.state import encode_states


class BadStateTrainer:
    def __init__(self, settings):
        self.problem = settings["problem"]

    def run(self, components):
        progress = {"step": 0}
        with components["dataset"].open() as (version_id, _):
            rng = np.random.default_rng(3).bit_generator.state
            if self.problem == "version":
                version_id = None
            else:
                rng["state"]["state"] = 3.75
            models = {name: components[name].state_dict() for name in ("generator", "discriminator")}
            training = {"step": 0, "rng": rng, "dataset_version": version_id}
            runtime.record_checkpoint(0, progress, encode_states(models, training, progress), [])
""",
        encoding="utf-8",
    )
    prepared = _gan(mnist_project, trainer={"steps": 1, "final_evaluators": None})
    prepared["plan"] = "train"
    source_trainer = next(part for part in prepared["components"] if part["name"] == "trainer")
    source_trainer.update(class_name="bad_gan_state.BadStateTrainer", settings={"problem": problem})
    source = _start(mnist_store, mnist_project, prepared)
    _wait(mnist_store, source)
    reader = Store(mnist_project / "data/mock/store", read_only=True)
    point, = _read(reader, "checkpoints", run_id=source)["checkpoints"]
    initial_versions = _read(reader, "versions")
    args = _gan(mnist_project, trainer={"steps": 1, "final_evaluators": None}, dataset={"validation_size": 3})
    args["plan"] = "train"
    resumed = _start(mnist_store, mnist_project, args, origin_run_id=source, link_kind="continuation",
                     link_checkpoint_id=point["checkpoint_id"])
    status = _wait(mnist_store, resumed, "failed")
    assert status["stages"] == [{"kind": "train", "state": "failed", "reason": reason}]
    assert _read(reader, "checkpoints", run_id=resumed)["checkpoints"] == []
    assert _usage(reader, resumed) == []
    assert _read(reader, "versions") == initial_versions

    args = _configuration(mnist_project, "gan/evaluate.yaml", dataset={"validation_size": 3},
                          evaluator={"count": 2})
    evaluated = _start(mnist_store, mnist_project, args, evaluation_input=_input(
        "checkpoint", input_checkpoint_id=point["checkpoint_id"],
    ))
    status = _wait(mnist_store, evaluated, "failed" if problem == "version" else "succeeded")
    evaluation, = _evaluations(reader, evaluated)
    assert evaluation["input_checkpoint_id"] == point["checkpoint_id"]
    if problem == "version":
        assert status["stages"][0]["reason"] == reason
        assert evaluation["measurements"] == []
        assert evaluation["aggregates"] == []
        assert evaluation["evaluation_blobs"] == []
    else:
        version, = initial_versions["versions"]
        assert len(evaluation["measurements"]) == 2
        assert {row["version_id"] for row in evaluation["measurements"]} == {version["version_id"]}
    assert _read(reader, "versions") == initial_versions


@pytest.mark.parametrize(("component", "split", "count"), [("validation", "validation", 4), ("evaluator", "test", 8)])
def test_gan_retains_incomplete_measurements_and_grid(mnist_store, mnist_project, component, split, count):
    args = _gan(mnist_project, **{component: {"count": count + 1}})
    run = _start(mnist_store, mnist_project, args)
    status = _wait(mnist_store, run, "failed")
    expected_reason = f"required {count + 1} samples, got {count}"
    if component == "validation":
        assert status["stages"] == [
            {"kind": "train", "state": "failed", "reason": expected_reason},
            {"kind": "evaluate", "state": "skipped"},
        ]
    else:
        assert status["stages"] == [
            {"kind": "train", "state": "succeeded"},
            {"kind": "evaluate", "state": "failed", "reason": expected_reason},
        ]
    incomplete = _evaluations(mnist_store, run)[-1]
    assert len(incomplete["measurements"]) == count
    assert all(row["value"]["split"] == split and row["value"]["provisional"] for row in incomplete["aggregates"])
    assert incomplete["evaluation_blobs"][0]["name"] == "generated.pgm"
    assert all(len(row["aggregate_inputs"]) == count for row in incomplete["aggregates"])

    evaluation = _configuration(mnist_project, f"gan/comparison_{split}.yaml", evaluator={"count": count})
    retry = _start(mnist_store, mnist_project, evaluation, evaluation_input=_input(
        "checkpoint", input_checkpoint_id=incomplete["input_checkpoint_id"],
    ))
    _wait(mnist_store, retry)
    measured, = _evaluations(mnist_store, retry)
    assert [row["value"] for row in measured["measurements"]] == [row["value"] for row in incomplete["measurements"]]
    assert all(not row["value"]["provisional"] for row in measured["aggregates"])
    assert measured["evaluation_blobs"][0]["digest"] == incomplete["evaluation_blobs"][0]["digest"]


def test_gan_compare_checks_matching_inputs_and_exports_the_run_ids(mnist_store, mnist_project, monkeypatch, capsys):
    from examples.mnist.gan import compare

    for name, step in (("train", 2), ("384_steps", 3)):
        (mnist_project / CONFIGS / f"gan/{name}.yaml").write_text(
            yaml.safe_dump(_gan(mnist_project, trainer={"steps": step})),
        )
    for split, count, seed in (("validation", 3, 11), ("test", 4, 12)):
        name = f"gan/comparison_{split}.yaml"
        args = _configuration(mnist_project, name, evaluator={"count": count, "seed": seed})
        (mnist_project / CONFIGS / name).write_text(yaml.safe_dump(args))
    monkeypatch.setattr(compare, "TRAINING", ((2, "train.yaml"), (3, "384_steps.yaml")))
    monkeypatch.setattr(compare, "EVALUATIONS", (("validation", 3, 11), ("test", 4, 12)))
    read = mnist_store.read

    def read_checkpoints_one_at_a_time(*args, **kwargs):
        if kwargs.get("record") == "checkpoints":
            kwargs["limit"] = 1
        return read(*args, **kwargs)

    monkeypatch.setattr(mnist_store, "read", read_checkpoints_one_at_a_time)
    compare.compare(mnist_store, project_root=mnist_project)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(row["step"], row["split"], row["count"]) for row in rows] == [
        (2, "validation", 3), (2, "test", 4), (3, "validation", 3), (3, "test", 4),
    ]
    assert len({row["training_run"] for row in rows}) == 2
    assert len({row["evaluation_run"] for row in rows}) == 4
    assert len({row["dataset_version"] for row in rows}) == 1
    assert all(len(row["grid_digest"]) == 64 for row in rows)
