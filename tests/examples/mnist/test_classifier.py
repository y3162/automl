"""Check classifier updates and the two paths for evaluating digit predictions."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from examples.mnist.classifier.model import FlattenImages, MLPClassifier, SoftmaxClassifier
from examples.mnist.classifier.trainer import MiniBatchSGD
from examples.mnist.model import ArrayModel


@pytest.mark.parametrize(("progress", "training"), [
    (None, {"pending_validation": False}),
    ({}, {"pending_validation": False}),
    ({"epoch": True}, {"pending_validation": False}),
    ({"epoch": -1}, {"pending_validation": False}),
    ({"epoch": 3}, {"pending_validation": False}),
    ({"epoch": 1}, {}),
    ({"epoch": 1}, {"pending_validation": 0}),
    ({"epoch": 0}, {"pending_validation": True}),
], ids=["no-progress", "missing-epoch", "boolean-epoch", "negative-epoch", "past-end",
        "missing-validation-state", "nonboolean-validation-state", "validation-before-training"])
def test_classifier_rejects_invalid_resume_state(progress, training):
    with pytest.raises(ValueError, match="invalid epoch or validation state"):
        MiniBatchSGD(epochs=2).validate_resume(training, progress)


def test_softmax_learns_digit_labels_and_restores_parameters(tmp_path):
    images = np.zeros((10, 1, 28, 28), dtype=np.float32)
    labels = np.arange(10)
    images[labels, 0, 0, labels] = 1
    transform = FlattenImages()
    features = transform.apply(images)
    np.testing.assert_array_equal(transform.apply(images, reproduction=features.reproduction).data, features.data)
    model = SoftmaxClassifier(seed=3)
    loss = model.update(features.data, labels, 1.0)
    assert 0 < model.update(features.data, labels, 1.0) < loss
    saved = model.state_dict()
    restored = SoftmaxClassifier.build({"seed": 1}, root=tmp_path, mode="restore", state=saved)
    np.testing.assert_array_equal(restored.predict(features.data), labels)
    with pytest.raises(ValueError, match="digit label"):
        restored.update(features.data, labels + 1, 1.0)


@pytest.mark.parametrize("target_logit", [0, -2e38])
def test_softmax_keeps_finite_large_logit_loss(target_logit):
    model = SoftmaxClassifier()
    model.parameters["bias"][:2] = [target_logit, 2e38]
    bias = model.parameters["bias"]
    expected = float(bias[1]) - float(bias[0])
    loss = model.update(np.zeros((2, 784), dtype=np.float32), [0, 0], 0.25)
    assert np.isfinite([expected, loss]).all()
    assert loss == pytest.approx(expected, abs=0, rel=1e-12)
    assert all(weights.dtype == np.float32 for weights in model.parameters.values())


def test_softmax_keeps_finite_updates_when_the_rate_exceeds_float32():
    model = SoftmaxClassifier()
    model.parameters["weight"].fill(0)
    model.parameters["bias"][0] = 20
    rate = 1e40
    loss = model.update(np.zeros((1, 784), dtype=np.float32), [0], rate)
    relative_mass = math.exp(-20)
    denominator = 1 + 9 * relative_mass
    displacement = rate * relative_mass / denominator
    expected_bias = [20 + 9 * displacement, *([-displacement] * 9)]
    bias = model.parameters["bias"]
    assert bias.dtype == np.float32
    assert np.isfinite([loss, *bias, *expected_bias]).all()
    assert loss == pytest.approx(math.log1p(9 * relative_mass), rel=2e-6, abs=0)
    np.testing.assert_allclose(bias, expected_bias, atol=0, rtol=2e-6)
    np.testing.assert_array_equal(model.parameters["weight"], 0)


def test_mlp_minibatch_gradients_match_cross_entropy(tmp_path):
    features = np.zeros((3, 784), dtype=np.float32)
    features[:, 0] = [1.0, -0.5, 0.75]
    labels = [1, 3, 4]
    probe = MLPClassifier(width=2)
    probe.parameters["hidden_weight"][0] = [1.0, -1.0]
    trained = MLPClassifier.build({"width": 2}, root=tmp_path, mode="restore", state=probe.state_dict())
    rate = 0.1
    trained.update(features, labels, rate)

    for name, index in (("hidden_weight", (0, 0)), ("hidden_bias", 1),
                        ("output_weight", (0, 1)), ("output_bias", 4)):
        before = probe.parameters[name][index].item()
        losses = []
        for offset in (-0.001, 0.001):
            probe.parameters[name][index] = before + offset
            _, logits = probe._forward(features)
            logits = logits.astype(np.float64)
            losses.append(np.mean(np.logaddexp.reduce(logits, axis=1) - logits[np.arange(3), labels]))
        probe.parameters[name][index] = before
        gradient = (before - trained.parameters[name][index].item()) / rate
        expected_gradient = (losses[1] - losses[0]) / 0.002
        assert np.isfinite([gradient, expected_gradient]).all()
        assert gradient == pytest.approx(expected_gradient, abs=0.0001)


def test_changing_mlp_width_retains_only_compatible_requested_weights(tmp_path):
    parent = MLPClassifier(width=2)
    parent.update(np.ones((1, 784), dtype=np.float32), [3], 0.25)
    saved = parent.state_dict()
    settings = {"width": 3, "seed": 11}
    fresh = MLPClassifier.build(settings, root=tmp_path, mode="new")
    child = MLPClassifier.build(settings, root=tmp_path, mode="initialize", state=saved, retain=["output_bias"])

    assert not np.array_equal(parent.parameters["output_bias"], fresh.parameters["output_bias"])
    np.testing.assert_array_equal(child.parameters["output_bias"], parent.parameters["output_bias"])
    initialized = ["hidden_bias", "hidden_weight", "output_weight"]
    assert child.initialization_report == {"retained": ["output_bias"], "initialized": initialized}
    for name in initialized:
        np.testing.assert_array_equal(child.parameters[name], fresh.parameters[name])
    with pytest.raises(ValueError, match="output_weight.*shape"):
        MLPClassifier.build(settings, root=tmp_path, mode="initialize", state=saved,
                            retain=["output_bias", "output_weight"])


def test_partial_initialization_replaces_head_and_retains_only_named_compatible_state(tmp_path):
    class OldHead(ArrayModel):
        def __init__(self):
            self.parameters = {
                "backbone.weight": np.array([3, -5], dtype=np.float32),
                "old_head.bias": np.array([43], dtype=np.float32),
            }

    class NewHead(ArrayModel):
        def __init__(self, width=2):
            self.parameters = {
                "backbone.weight": np.zeros(width, dtype=np.float32),
                "new_head.bias": np.array([17, 23], dtype=np.float32),
            }

    checkpoint = OldHead().state_dict()
    options = {"root": tmp_path, "mode": "initialize", "state": checkpoint}
    model = NewHead.build({}, retain=["backbone.weight"], **options)
    assert set(model.parameters) == {"backbone.weight", "new_head.bias"}
    np.testing.assert_array_equal(model.parameters["backbone.weight"], [3, -5])
    np.testing.assert_array_equal(model.parameters["new_head.bias"], [17, 23])
    assert model.initialization_report == {"retained": ["backbone.weight"], "initialized": ["new_head.bias"]}

    for name in ("old_head.bias", "new_head.bias"):
        with pytest.raises(ValueError, match="unknown or missing parameter"):
            NewHead.build({}, retain=[name], **options)
    with pytest.raises(ValueError, match="backbone.weight.*shape"):
        NewHead.build({"width": 3}, retain=["backbone.weight"], **options)


@pytest.mark.parametrize(("train_config", "test_limit"), [("train", 5), ("mlp", None)])
def test_classifier_scores_best_checkpoint_and_reuses_predictions(mnist_experiment, train_config, test_limit):
    experiment = mnist_experiment
    configs = Path("configs/examples/mnist/classifier")
    dataset = {"settings": {"validation_size": 6}}
    for name in ("train", "evaluate"):
        overrides = {"dataset": dataset, "evaluator": {"settings": {"limit": test_limit}}}
        if name == "train":
            overrides["trainer"] = {"settings": {"limit": 16, "batch_size": 5, "epochs": 2}}
            overrides["validation"] = {"settings": {"limit": 2}}
        parent = train_config if name == "train" else name
        config = {"extends": (configs / f"{parent}.yaml").as_posix(), "components": overrides}
        (experiment.source / f"{name}.yaml").write_text(yaml.safe_dump(config))

    branch = experiment.branch()
    run = experiment.start(branch, "train.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["stages"] == {"train": "succeeded", "evaluate": "succeeded"}, status
    history = experiment.history(run)
    usage = history["usage"]
    batches = usage["batches"]
    assert [batch["batch_id"] for batch in batches] == list(range(1, 9))
    assert all(batch["complete"] for batch in batches)
    assert [row["batch_id"] for row in usage["records"]] == [batch["batch_id"] for batch in batches]
    assert [len(row["sample_ids"]) for row in usage["records"]] == [5, 5, 5, 1] * 2
    epoch_orders = [
        [sid for row in usage["records"] if row["details"]["epoch"] == epoch for sid in row["sample_ids"]]
        for epoch in (1, 2)
    ]
    for order in epoch_orders:
        assert len(order) == 16 and set(order) == {f"train/{i}" for i in range(16)}
    assert epoch_orders[0] != epoch_orders[1]
    validations = experiment.list_evaluations(run, limit=3)["evaluations"]
    assert all(e["conditions"]["versions"] == status["dataset_versions"] for e in validations)
    first, second, test = validations
    for epoch, evaluation in enumerate((first, second), 1):
        assert evaluation["target"]["progress"] == {"epoch": epoch}
        assert evaluation["result"]["count"] == 2
        rows = experiment.read_results(run, evaluation["evaluation_id"], limit=8)["results"]
        assert [row["result_id"] for row in rows] == ["train/18", "train/19"]
    # With these two validation images the better checkpoint precedes the last one.
    assert first["result"]["accuracy"] > second["result"]["accuracy"]
    checkpoints = [a for a in history["artifacts"] if a["kind"] == "checkpoint"]
    best, = (a for a in checkpoints if a["details"]["progress"] == {"epoch": 1})
    assert test["target"]["checkpoint_id"] == best["id"]
    assert test["target"]["metric"]["evaluation_id"] == first["evaluation_id"]

    artifact = test["result"]["prediction_artifact"]
    original = experiment.read_results(run, test["evaluation_id"], limit=8)["results"]
    expected_count = 8 if test_limit is None else test_limit
    assert test["result"]["count"] == expected_count
    assert [row["result_id"] for row in original] == [f"test/{i}" for i in range(expected_count)]
    saved, = (a for a in history["artifacts"] if a["id"] == artifact)
    predictions = json.loads((experiment.root / saved["files"]["predictions.json"]["path"]).read_bytes())
    assert predictions == {row["result_id"]: row["value"]["prediction"] for row in original}
    rescored = experiment.start(branch, "evaluate.yaml", prediction_artifact=artifact)
    assert experiment.wait(rescored, timeout=60)["status"] == "succeeded"
    after, = experiment.list_evaluations(rescored, limit=1)["evaluations"]
    assert after["target"]["prediction_artifact"] == artifact
    assert after["result"]["accuracy"] == test["result"]["accuracy"]
    repeated = experiment.read_results(rescored, after["evaluation_id"], limit=8)["results"]
    assert [(row["result_id"], row["value"]) for row in original] == [
        (row["result_id"], row["value"]) for row in repeated
    ]
    assert experiment.verify(run)["ready"] and experiment.verify(rescored)["ready"]


def test_linear_and_mlp_use_the_same_images_in_the_same_batches(mnist_experiment):
    experiment = mnist_experiment
    batches = {}
    for model in ("train", "mlp"):
        path = f"{model}.yaml"
        (experiment.source / path).write_text(yaml.safe_dump({
            "extends": f"configs/examples/mnist/classifier/{model}.yaml", "plan": ["train"],
            "components": {"trainer": {"settings": {"limit": 16, "epochs": 2, "batch_size": 5, "seed": 17}},
                           "dataset": {"settings": {"validation_size": 6}}},
        }))
        run = experiment.start(experiment.branch(), path)
        status = experiment.wait(run, timeout=60)
        assert status["status"] == "succeeded", status
        records = experiment.training_usage(run)["records"]
        batches[model] = [(r["dataset_version"], r["details"]["epoch"], r["batch_id"], r["sample_ids"])
                          for r in records]
    assert len(batches["train"]) == 8
    assert batches["train"] == batches["mlp"]


@pytest.mark.parametrize(("predictions", "confirmed", "reason"), [
    ("{}", {}, "no prediction for MNIST sample 'test/0'"),
    ('{"test/0": 7, "test/1": 1}', {"test/0": 7, "test/1": 1}, "no prediction for MNIST sample 'test/2'"),
    ('{"test/0": 0, "test/1": 10}', {}, "invalid digit prediction for MNIST sample 'test/1'"),
    ('{"test/0": 0, "test/1": true}', {}, "invalid digit prediction for MNIST sample 'test/1'"),
    ('{"test/0": 0, "test/0": 1}', {}, "duplicate prediction for MNIST sample 'test/0'"),
])
def test_invalid_predictions_keep_only_confirmed_digit_measurements(mnist_experiment, predictions, confirmed, reason):
    experiment = mnist_experiment
    config = {"extends": "configs/examples/mnist/classifier/evaluate.yaml",
              "components": {"dataset": {"settings": {"validation_size": 4}}}}
    (experiment.source / "score.yaml").write_text(yaml.safe_dump(config))
    (experiment.source / "digits.json").write_text(predictions)
    run = experiment.start(experiment.branch(), "score.yaml", predictions="digits.json")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "failed" and status["stages"] == {"evaluate": "failed"}, status

    evaluation, = experiment.list_evaluations(run, limit=1)["evaluations"]
    eid = evaluation["evaluation_id"]
    failed = experiment.get_evaluation(run, eid)
    assert (failed["state"], failed["complete"], failed["result_count"]) == ("failed", None, len(confirmed))
    assert reason in failed["reason"]
    page = experiment.read_results(run, eid, limit=8)
    assert page["evaluation_state"] == "failed" and page["next_cursor"] is None
    assert [row["result_id"] for row in page["results"]] == list(confirmed)
    for label, row in enumerate(page["results"]):
        assert row["target"]["dataset_version"] == status["dataset_versions"]["dataset"]
        prediction = confirmed[row["result_id"]]
        assert row["value"] == {"correct": prediction == label, "prediction": prediction, "label": label}
    assert experiment.list_aggregates(run, eid, limit=1)["aggregates"] == []


def test_resume_repeats_pending_digit_validation_before_the_next_epoch(mnist_experiment):
    experiment = mnist_experiment
    source = experiment.source
    (source / "stop_validation.py").write_text("""
from automl.experiment import Experiment
from examples.mnist.classifier.evaluation import Accuracy

class StopAtValidation(Accuracy):
    def evaluate(self, components, context, model, *, predictions=None):
        if (components.root / "stop-at-validation").exists():
            Experiment(context.store.root, source=components.root).stop(context.run_id)
        return super().evaluate(components, context, model, predictions=predictions)
""")
    (source / "epochs.yaml").write_text(yaml.safe_dump({
        "extends": "configs/examples/mnist/classifier/train.yaml", "components": {
            "dataset": {"settings": {"validation_size": 4}},
            "trainer": {"settings": {"epochs": 2, "limit": 6, "batch_size": 4}},
            "validation": {"implementation": "stop_validation.StopAtValidation", "settings": {"split": "validation"}},
        },
    }))
    reference = experiment.start(experiment.branch(), "epochs.yaml")
    assert experiment.wait(reference, timeout=60)["status"] == "succeeded"
    marker = source / "stop-at-validation"
    marker.touch()
    branch = experiment.branch()
    stopped = experiment.start(branch, "epochs.yaml")
    status = experiment.wait(stopped, timeout=60)
    assert status["stages"] == {"train": "interrupted", "evaluate": "skipped"}, status
    pending, = (a for a in experiment.history(stopped)["artifacts"] if a["kind"] == "checkpoint")
    assert pending["details"]["progress"] == {"epoch": 1}
    assert status["resume_availability"] == {"state": "candidate_unverified", "checkpoint_id": pending["id"]}
    interrupted, = experiment.list_evaluations(stopped, limit=3)["evaluations"]
    assert (interrupted["state"], interrupted["complete"]) == ("interrupted", None)

    marker.unlink()
    resumed = experiment.resume(branch)
    outcome = experiment.wait(resumed, timeout=60)
    assert outcome["status"] == "succeeded" and outcome["resume_checkpoint"] == pending["id"], outcome
    first, second, test = experiment.list_evaluations(resumed, limit=3)["evaluations"]
    assert [e["target"]["progress"] for e in (first, second)] == [{"epoch": 1}, {"epoch": 2}]
    assert first["complete"] and second["complete"] and test["complete"]

    def used_batches(run):
        return [(r["details"]["epoch"], r["sample_ids"]) for r in experiment.training_usage(run)["records"]]

    assert used_batches(stopped) + used_batches(resumed) == used_batches(reference)

    def epoch_states(run):
        return [(a["details"]["progress"]["epoch"], a["files"]["states"]["sha256"])
                for a in experiment.history(run)["artifacts"] if a["kind"] == "checkpoint"]

    expected = epoch_states(reference)
    assert [epoch for epoch, _ in expected] == [1, 2]
    assert epoch_states(resumed) == expected
