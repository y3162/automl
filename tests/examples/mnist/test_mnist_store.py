"""Exercise the public Store contract with small external IDX files."""

import json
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

from automl.experiment import Error, Store
from automl.experiment.state import decode_states
from examples.mnist.gan.model import Discriminator, Generator
from examples.mnist.prepare import CORPUS_PATH, deployed_files, setup_data


CONFIGS = Path("configs/examples/mnist")


def _configuration(project, relative, **adjustments):
    args = yaml.safe_load((project / CONFIGS / relative).read_text(encoding="utf-8"))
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


def _usage(store, run):
    return _read(store, "usages", run_id=run)["usages"]


def _input(kind, **values):
    return {
        "input_kind": kind, "input_checkpoint_id": None, "input_version_id": None,
        "input_measurement_evaluation_id": None, "input_measurement_version_id": None,
        "input_measurement_sample_id": None, **values,
    }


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
    assert [row["value"] for row in rescored["measurements"]] == [row["value"] for row in test["measurements"]]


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


def test_classifier_resumes_interrupted_validation_at_saved_epoch(mnist_store, mnist_project):
    args = _configuration(mnist_project, "classifier/train.yaml", trainer={"epochs": 2, "limit": 6, "batch_size": 4},
                          validation={"limit": 3}, evaluator={"limit": 5})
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
    assert len(_evaluations(mnist_store, resumed)) == 3


def test_copy_and_reevaluate_mnist_with_the_recorded_external_version(mnist_store, mnist_project, tmp_path):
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
    shutil.copyfile(original_root / "store.sqlite", copied_root / "store.sqlite")
    shutil.copytree(original_root / "blobs", copied_root / "blobs")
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
    after = _start(restored, clone, evaluation, evaluation_input=evaluation_input)
    _wait(restored, after)
    measured, = _evaluations(restored, after)
    assert measured["input_checkpoint_id"] == test["input_checkpoint_id"]
    assert [row["value"] for row in measured["measurements"]] == [row["value"] for row in test["measurements"]]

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
        expected = np.rint(generated.reshape(28, 28) * 255).astype(np.uint8)
        np.testing.assert_array_equal(tiles[index], expected)
        images.append(image.reshape(28, 28))
        fake.append(expected / 255)
        value = row["value"]
        assert (value["generation_index"], value["generation_seed"]) == (index, 12)
        logits = discriminator.logits(image).item(), discriminator.logits(generated).item()
        assert (value["real_logit"], value["generated_logit"]) == pytest.approx(logits)
        losses.append((np.logaddexp(0, -logits[0]) + np.logaddexp(0, logits[1])) / 2)
    loss, mae = test["aggregates"]
    assert loss["value"]["value"] == pytest.approx(np.mean(losses))
    assert mae["value"]["value"] == pytest.approx(np.abs(np.mean(images, axis=0) - np.mean(fake, axis=0)).mean())


def test_gan_initialization_can_restore_only_the_named_generator(mnist_store, mnist_project):
    args = _gan(mnist_project)
    trained = _start(mnist_store, mnist_project, args)
    _wait(mnist_store, trained)
    points = _read(mnist_store, "checkpoints", run_id=trained)["checkpoints"]
    source = _checkpoint_state(mnist_store, points[-1])
    changed = _gan(mnist_project, trainer={"steps": 1, "final_evaluators": None}, discriminator={"seed": 8})
    changed["plan"] = "train"
    initialized = _start(mnist_store, mnist_project, changed, link_kind="initialization",
                         link_checkpoint_id=points[-1]["checkpoint_id"], initial_components=["generator"])
    _wait(mnist_store, initialized)
    run = _read(mnist_store, "run", run_id=initialized)
    assert run["origin_run_id"] == trained
    initial, _ = _read(mnist_store, "checkpoints", run_id=initialized)["checkpoints"]
    state = _checkpoint_state(mnist_store, initial)
    assert state["progress"] == {"step": 0}
    assert state["models"]["generator"] == source["models"]["generator"]
    assert state["models"]["discriminator"] == Discriminator(seed=8).state_dict()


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
    compare.compare(mnist_store, project_root=mnist_project)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(row["step"], row["split"], row["count"]) for row in rows] == [
        (2, "validation", 3), (2, "test", 4), (3, "validation", 3), (3, "test", 4),
    ]
    assert len({row["training_run"] for row in rows}) == 2
    assert len({row["evaluation_run"] for row in rows}) == 4
    assert len({row["dataset_version"] for row in rows}) == 1
    assert all(len(row["grid_digest"]) == 64 for row in rows)
