"""Exercise a two-model checkpoint and deterministic GAN sampling on CPU."""

from itertools import islice

import numpy as np
import pytest
import yaml

from automl.experiment import ExperimentError
from automl.experiment.state import decode_states
from examples.mnist.data import MnistDataset
from examples.mnist.gan.experiment import AdversarialTrainer, mean_image_mae
from examples.mnist.gan.model import Discriminator, Generator


def test_mean_image_mae_uses_only_occupied_quantized_tiles():
    left = np.zeros((28, 28), dtype=np.uint8)
    left[:, :14] = 255
    right = 255 - left
    sheet = np.block([[left, right], [left, np.full_like(left, 255)]])
    pgm = b"P5\n56 56\n255\n" + sheet.tobytes()
    real_mean = np.where(left > 0, 0.25, 0.75)
    # Generated mean is 2/3 on the left and 1/3 on the right.
    actual_mae = mean_image_mae(real_mean, pgm, 3)
    expected_mae = 5 / 12
    assert np.isfinite([actual_mae, expected_mae]).all()
    assert actual_mae == pytest.approx(expected_mae)


@pytest.mark.parametrize(("step", "progress"), [
    (1, {"step": True}), (1, {"step": 1.0}), (True, {"step": 1}),
    (2, {"step": 1}), (1, {}), (-1, {"step": -1}), (3, {"step": 3}),
], ids=["boolean-progress", "fractional-type-progress", "boolean-training-step", "disagreement",
        "missing-step", "negative-step", "past-end"])
def test_gan_rejects_invalid_resume_step(step, progress):
    training = {"step": step, "rng": np.random.default_rng(3).bit_generator.state}
    with pytest.raises(ValueError, match="invalid step"):
        AdversarialTrainer(steps=2).validate_resume(training, progress)


def test_adversarial_updates_change_both_models():
    generator = Generator(latent_dim=3)
    discriminator = Discriminator()
    noise = np.random.default_rng(17).standard_normal((4, 3), dtype=np.float32)
    real = np.zeros((4, 784), dtype=np.float32)
    fake = generator.generate(noise)
    initial_logits = discriminator.logits(fake)
    loss = discriminator.update(real, fake, rate=0.001)
    assert np.isfinite(loss)
    assert np.all(discriminator.logits(fake) < initial_logits)

    gradient, loss = discriminator.generator_gradient(fake)
    generator.update(noise, fake, gradient, rate=0.01)
    updated = generator.generate(noise)
    assert np.all((0 <= updated) & (updated <= 1))
    assert discriminator.generator_gradient(updated)[1] < loss


@pytest.mark.parametrize("failure", ["update", "save"])
def test_invalid_generator_update_or_snapshot_cannot_become_a_required_checkpoint(mnist_experiment, failure):
    exp = mnist_experiment
    implementation = "examples.mnist.gan.model.Generator"
    rate = 1e22
    if failure == "save":
        # A custom producer can still return a bad archive after a valid
        # update. Verify the legacy checkpoint gate independently.
        (exp.source / "invalid_snapshot.py").write_text("""
from io import BytesIO

import numpy as np

from examples.mnist.gan.model import Generator


class InvalidSnapshotGenerator(Generator):
    def __init__(self, latent_dim=16, seed=1):
        super().__init__(latent_dim, seed)
        self.updated = False

    def update(self, noise, images, image_gradient, rate):
        super().update(noise, images, image_gradient, rate)
        self.updated = True

    def state_dict(self):
        if not self.updated:
            return super().state_dict()
        stream = BytesIO()
        np.savez(stream, **{**self.parameters, "weight": np.full_like(self.parameters["weight"], np.inf)})
        return stream.getvalue()
""", encoding="utf-8")
        implementation = "invalid_snapshot.InvalidSnapshotGenerator"
        rate = .05
    config = {
        "plan": ["train"],
        "components": {
            "dataset": {"implementation": "examples.mnist.data.MnistDataset", "settings": {"validation_size": 1}},
            "generator": {"implementation": implementation, "settings": {"latent_dim": 2}},
            "discriminator": {"implementation": "examples.mnist.gan.model.Discriminator"},
            "trainer": {"implementation": "examples.mnist.gan.experiment.AdversarialTrainer", "settings": {
                "steps": 1, "batch_size": 2, "train_limit": 1, "rate": rate, "seed": 3,
            }},
        },
    }
    (exp.source / "invalid-gan.yaml").write_text(yaml.safe_dump(config))
    run = exp.start(exp.branch(), "invalid-gan.yaml")
    status = exp.wait(run, timeout=60)
    assert status["status"] == "failed" and status["stages"] == {"train": "failed"}, status

    history = exp.history(run)
    assert [a["kind"] for a in history["artifacts"] if a["kind"] in {"start_state", "checkpoint"}] == ["start_state"]
    failed = [e["payload"] for e in history["events"] if e["kind"] == "checkpoint_failed"]
    progress = [e["payload"] for e in history["events"] if e["kind"] == "training_progress"]
    usage = exp.training_usage(run)
    assert usage["commits"] == []
    if failure == "update":
        assert "non-finite updated parameter" in status["stage_reasons"]["train"]
        assert failed == progress == usage["records"] == []
    else:
        assert "non-finite value" in status["stage_reasons"]["train"]
        failure_record, = failed
        assert failure_record["progress"] == {"step": 1}
        assert failure_record["state_error"]["details"]["component"] == "generator"
        step, = progress
        assert np.isfinite([step["discriminator_loss"], step["generator_loss"]]).all()
        assert [record["committed"] for record in usage["records"]] == [False]


@pytest.fixture
def gan_experiment(mnist_experiment):
    config = {
        "extends": "configs/examples/mnist/gan/train.yaml",
        "components": {
            "dataset": {"settings": {"validation_size": 4}},
            "trainer": {"settings": {"steps": 5, "save_every": 3, "batch_size": 3, "train_limit": 2}},
            "validation": {"settings": {"count": 3}},
            "evaluator": {"settings": {"count": 4}},
        },
    }
    (mnist_experiment.source / "train.yaml").write_text(yaml.safe_dump(config))
    return mnist_experiment


@pytest.fixture
def trained_gan(gan_experiment):
    run = gan_experiment.start(gan_experiment.branch(), "train.yaml")
    status = gan_experiment.wait(run, timeout=60)
    assert status["stages"] == {"train": "succeeded", "evaluate": "succeeded"}, status
    return run, status


def test_gan_resume_restores_both_models_and_noise_sequence(gan_experiment, trained_gan):
    experiment = gan_experiment
    run, status = trained_gan
    history = experiment.history(run)
    progress = [event["payload"] for event in history["events"] if event["kind"] == "training_progress"]
    assert [entry["step"] for entry in progress] == [1, 2, 3, 4, 5]
    assert all(np.isfinite([entry["discriminator_loss"], entry["generator_loss"]]).all() for entry in progress)
    first, last = [a for a in history["artifacts"] if a["kind"] == "checkpoint"]
    assert [a["details"]["progress"] for a in [first, last]] == [{"step": 3}, {"step": 5}]
    assert last["details"]["model_names"] == ["discriminator", "generator"]
    records = history["usage"]["records"]
    assert [row["batch_id"] for row in records] == [1, 2, 3, 4, 5]
    # A three-image batch drawn from two eligible images must retain repeated IDs.
    for row in records:
        assert len(row["sample_ids"]) == 3 and set(row["sample_ids"]) <= {"train/0", "train/1"}
    assert {sid for row in records for sid in row["sample_ids"]} == {"train/0", "train/1"}
    assert experiment.training_usage(run, checkpoint=first["id"])["records"] == records[:3]
    validation, test = experiment.list_evaluations(run, limit=2)["evaluations"]
    assert validation["result"]["count"] == 3 and test["result"]["count"] == 4
    assert validation["target"]["checkpoint_id"] == test["target"]["checkpoint_id"] == last["id"]
    grid_id = test["result"]["sample_grid"]
    grid = next(a["files"]["generated.pgm"] for a in history["artifacts"] if a["id"] == grid_id)

    # Both states are healthy. Replaying the last two updates belongs to a new branch.
    branch = status["branch"]
    with pytest.raises(ExperimentError, match="new branch"):
        experiment.resume(branch, checkpoint=first["id"])
    child = experiment.resume(branch, checkpoint=first["id"], new_branch=True, request_id="replay-steps")
    assert child == experiment.resume(branch, checkpoint=first["id"], new_branch=True, request_id="replay-steps")
    assert child["branch_id"] != branch
    continued = experiment.wait(child["run_id"], timeout=60)
    assert continued["status"] == "succeeded", continued
    assert (continued["resume_from"], continued["resume_checkpoint"]) == (run, first["id"])
    assert continued["dataset_versions"] == status["dataset_versions"]
    assert experiment.verify(child["run_id"])["ready"]
    replay = experiment.history(child["run_id"])
    assert [r["batch_id"] for r in replay["usage"]["records"]] == [4, 5]
    end, = [a for a in replay["artifacts"] if a["kind"] == "checkpoint"]
    assert end["files"]["states"]["sha256"] == last["files"]["states"]["sha256"]

    # Retain only the intermediate checkpoint in this isolated test store.
    # The next run must repeat the final two updates, including their random draws.
    experiment.delete_checkpoint(last["id"])
    resumed = experiment.resume(status["branch"])
    status = experiment.wait(resumed, timeout=60)
    assert status["status"] == "succeeded", status
    assert status["resume_checkpoint"] == first["id"]
    replayed = experiment.history(resumed)

    def draws(rows):
        return [(r["batch_id"], r["sample_ids"], r["details"]["noise_seed"]) for r in rows]

    assert draws(replayed["usage"]["records"]) == draws(records[3:])
    checkpoint, = [a for a in replayed["artifacts"] if a["kind"] == "checkpoint"]
    assert checkpoint["details"]["usage_range"] == 2
    assert checkpoint["files"]["states"]["sha256"] == last["files"]["states"]["sha256"]
    _, retest = experiment.list_evaluations(resumed, limit=2)["evaluations"]
    assert retest["result"]["discriminator_loss"] == test["result"]["discriminator_loss"]
    regenerated = next(a for a in replayed["artifacts"] if a["id"] == retest["result"]["sample_grid"])
    assert regenerated["files"]["generated.pgm"]["sha256"] == grid["sha256"]
    assert experiment.verify(resumed)["ready"]


def test_gan_checkpoint_reproduces_the_updates_from_recorded_images_and_noise(gan_experiment, trained_gan):
    experiment = gan_experiment
    run, status = trained_gan
    components = status["config"]["components"]
    catalog = MnistDataset.build(components["dataset"]["settings"], root=experiment.source)
    dataset = catalog.open_version(status["dataset_versions"]["dataset"])
    generator = Generator(**components["generator"]["settings"])
    discriminator = Discriminator(**components["discriminator"]["settings"])
    rate = components["trainer"]["settings"]["rate"]
    history = experiment.history(run)
    progress = [e["payload"] for e in history["events"] if e["kind"] == "training_progress"]

    for batch, logged in zip(history["usage"]["records"], progress, strict=True):
        assert batch["dataset_version"] == status["dataset_versions"]["dataset"]
        assert batch["split"] == "train" and batch["batch_id"] == logged["step"]
        images = np.stack([dataset.get_sample(sid).data.reshape(784) for sid in batch["sample_ids"]])
        rng = np.random.default_rng(batch["details"]["noise_seed"])
        noise = rng.standard_normal((len(images), generator.latent_dim), dtype=np.float32)
        fake = generator.generate(noise)
        discriminator_loss = discriminator.update(images, fake, rate)
        gradient, generator_loss = discriminator.generator_gradient(fake)
        generator.update(noise, fake, gradient, rate)
        assert np.isfinite([
            logged["discriminator_loss"], discriminator_loss, logged["generator_loss"], generator_loss,
        ]).all()
        assert logged["discriminator_loss"] == pytest.approx(discriminator_loss)
        assert logged["generator_loss"] == pytest.approx(generator_loss)

    last = max((a for a in history["artifacts"] if a["kind"] == "checkpoint"), key=lambda a: a["order"])
    states = decode_states((experiment.root / last["files"]["states"]["path"]).read_bytes())
    assert states["models"]["generator"] == generator.state_dict()
    assert states["models"]["discriminator"] == discriminator.state_dict()


def test_gan_evaluation_measures_the_real_split_and_the_generated_grid(gan_experiment, trained_gan):
    experiment = gan_experiment
    run, status = trained_gan
    artifacts = {a["id"]: a for a in experiment.history(run)["artifacts"]}
    validation, test = experiment.list_evaluations(run, limit=2)["evaluations"]
    checkpoint = artifacts[test["target"]["checkpoint_id"]]
    states = decode_states((experiment.root / checkpoint["files"]["states"]["path"]).read_bytes())
    components = status["config"]["components"]
    version = status["dataset_versions"]["dataset"]
    dataset = MnistDataset.build(components["dataset"]["settings"], root=experiment.source).open_version(version)
    generator = Generator.build(components["generator"]["settings"],
                                root=experiment.source, mode="restore", state=states["models"]["generator"])
    discriminator = Discriminator.build(components["discriminator"]["settings"], root=experiment.source,
                                        mode="restore", state=states["models"]["discriminator"])

    for evaluation, split, seed, count in ((validation, "validation", 11, 3), (test, "test", 12, 4)):
        assert evaluation["conditions"]["split"] == split
        assert evaluation["target"]["checkpoint_id"] == checkpoint["id"]
        grid = artifacts[evaluation["result"]["sample_grid"]]["files"]["generated.pgm"]
        magic, dims, depth, pixels = (experiment.root / grid["path"]).read_bytes().split(b"\n", 3)
        assert (magic, dims, depth) == (b"P5", b"56 56", b"255")
        sheet = np.frombuffer(pixels, dtype=np.uint8).reshape(56, 56)
        rng = np.random.default_rng(seed)
        eid = evaluation["evaluation_id"]
        records = experiment.read_results(run, eid, limit=count)["results"]
        samples = islice(dataset.iter_samples(split=split), count)
        losses, real_images, saved_tiles = [], [], []
        for index, (sample, record) in enumerate(zip(samples, records, strict=True)):
            noise = rng.standard_normal((1, generator.latent_dim), dtype=np.float32)
            fake = generator.generate(noise)
            expected = np.rint(255 * fake).astype(np.uint8).reshape(28, 28)
            row, col = divmod(index, 2)
            tile = sheet[28 * row:28 * (row + 1), 28 * col:28 * (col + 1)]
            np.testing.assert_array_equal(tile, expected)
            saved_tiles.append(tile.astype(np.float64) / 255)
            real_images.append(sample.data.reshape(28, 28))
            assert record["result_id"] == sample.sample_id
            assert record["target"] == {"sample_id": sample.sample_id, "dataset_version": version, "split": split,
                                        "generation_seed": seed, "generation_index": index}
            real_logit = discriminator.logits(sample.data.reshape(1, 784)).item()
            generated_logit = discriminator.logits(fake).item()
            loss = (np.logaddexp(0, -real_logit) + np.logaddexp(0, generated_logit)) / 2
            expected = {"real_logit": real_logit, "generated_logit": generated_logit, "loss": loss}
            assert np.isfinite([*record["value"].values(), *expected.values()]).all()
            assert record["value"] == pytest.approx(expected)
            losses.append(loss)
        assert len(losses) == evaluation["result"]["count"] == count
        aggregate = experiment.get_aggregate(run, eid, "discriminator_loss")
        assert evaluation["complete"] is True and aggregate["provisional"] is False
        expected_loss = np.mean(losses)
        assert np.isfinite([aggregate["value"], evaluation["result"]["discriminator_loss"], expected_loss]).all()
        assert aggregate["value"] == evaluation["result"]["discriminator_loss"] == pytest.approx(expected_loss)

        mae = experiment.get_aggregate(run, eid, "mean_image_mae")
        assert mae["conditions"]["sample_grid"] == evaluation["result"]["sample_grid"]
        assert not mae["provisional"] and mae["conditions"]["actual_count"] == count
        expected_mae = np.abs(np.mean(real_images, axis=0, dtype=np.float64) - np.mean(saved_tiles, axis=0)).mean()
        assert np.isfinite([mae["value"], evaluation["result"]["mean_image_mae"], expected_mae]).all()
        assert mae["value"] == evaluation["result"]["mean_image_mae"] == pytest.approx(expected_mae)


@pytest.mark.parametrize(("component", "split", "sample_ids", "stages"), [
    ("validation", "validation", [f"train/{i}" for i in range(20, 24)],
     {"train": "failed", "evaluate": "skipped"}),
    ("evaluator", "test", [f"test/{i}" for i in range(8)],
     {"train": "succeeded", "evaluate": "failed"}),
], ids=["validation-too-short", "test-too-short"])
def test_incomplete_gan_evaluation_preserves_measurements_and_can_be_repeated(
        gan_experiment, component, split, sample_ids, stages):
    experiment = gan_experiment
    count = len(sample_ids)
    config = {"extends": "train.yaml", "components": {component: {"settings": {"count": count + 1}}}}
    (experiment.source / "short-split.yaml").write_text(yaml.safe_dump(config))
    branch = experiment.branch()
    run = experiment.start(branch, "short-split.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "failed" and status["stages"] == stages, status
    reason = f"required {count + 1} samples, got {count}"
    assert status["stage_reasons"]["train" if component == "validation" else "evaluate"] == reason
    if component == "validation":
        assert status["stage_reasons"]["evaluate"] == "前段の学習が失敗したため"

    evaluations = experiment.list_evaluations(run, limit=3)["evaluations"]
    assert [e["conditions"]["split"] for e in evaluations] == (
        ["validation"] if component == "validation" else ["validation", "test"])
    eid = evaluations[-1]["evaluation_id"]
    failed = experiment.get_evaluation(run, eid)
    assert (failed["state"], failed["complete"], failed["reason"], failed["result_count"]) == (
        "failed", False, reason, count)
    measured = experiment.read_results(run, eid, limit=count)["results"]
    assert [row["result_id"] for row in measured] == sample_ids
    loss = experiment.get_aggregate(run, eid, "discriminator_loss")
    assert loss["provisional"] is True
    pair_losses = []
    seed = failed["conditions"]["settings"]["seed"]
    for index, row in enumerate(measured):
        assert (row["target"]["generation_index"], row["target"]["generation_seed"]) == (index, seed)
        value = row["value"]
        pair_loss = (np.logaddexp(0, -value["real_logit"]) + np.logaddexp(0, value["generated_logit"])) / 2
        assert np.isfinite([*value.values(), pair_loss]).all()
        assert value["loss"] == pytest.approx(pair_loss)
        pair_losses.append(pair_loss)
    expected_loss = np.mean(pair_losses)
    assert np.isfinite([loss["value"], expected_loss]).all()
    assert loss["value"] == pytest.approx(expected_loss)
    inputs = experiment.read_aggregate_inputs(run, eid, "discriminator_loss", limit=count)["inputs"]
    assert [(r["run_id"], r["evaluation_id"], r["result_id"]) for r in inputs] == [
        (run, eid, sample_id) for sample_id in sample_ids]

    # Repeat exactly the same measurements, changing only the required count.
    settings = {**failed["conditions"]["settings"], "count": count}
    (experiment.source / "retry.yaml").write_text(yaml.safe_dump({
        "components": {"evaluator": {"settings": settings}},
    }))
    checkpoint = failed["target"]["checkpoint_id"]
    retried = experiment.start(branch, "retry.yaml", evaluate=checkpoint)
    outcome = experiment.wait(retried, timeout=60)
    assert outcome["stages"] == {"evaluate": "succeeded"}, outcome
    again, = experiment.list_evaluations(retried, limit=1)["evaluations"]
    assert again["target"]["checkpoint_id"] == checkpoint
    assert again["complete"] is True
    final_loss = experiment.get_aggregate(retried, again["evaluation_id"], "discriminator_loss")
    assert final_loss["conditions"]["split"] == split
    assert final_loss["provisional"] is False and final_loss["value"] == loss["value"]
    assert experiment.get_evaluation(run, eid) == failed
