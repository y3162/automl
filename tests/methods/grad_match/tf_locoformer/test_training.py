"""Store integration for TF-Locoformer training, continuation and evaluation."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from automl.experiment import Store, load_start_config
from automl.experiment.manager import shutdown
from automl.experiment.state import decode_states
from automl.paths import store_work_directory

torch = pytest.importorskip("torch")

PROJECT = Path(__file__).resolve().parents[4]
CONFIGS = PROJECT / "configs/grad_match/tf_locoformer/v1"


def _configure_alternate_components(project, parts):
    fixture = Path(__file__).with_name("worker_components.py")
    shutil.copy2(fixture, project / "src" / fixture.name)
    parts["model"]["class_name"] = "worker_components.GainModel"
    parts["model"]["settings"]["initial_gain"] = 0.75
    parts["transform"].update(class_name="worker_components.GainChunkTransform", settings={"gain": 0.5})


@pytest.fixture
def experiment(dns_fixture, recipe_manifest, tmp_path, monkeypatch, request):
    snapshot, corpus, ids = dns_fixture
    config = load_start_config(CONFIGS / "train.yaml")
    evaluation_config = load_start_config(CONFIGS / "evaluate.yaml")
    evaluator, = (item for item in evaluation_config["components"] if item["role"] == "evaluator")
    project = tmp_path / "project"
    shutil.copytree(PROJECT / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (project / "data").mkdir()
    parts = {item["name"]: item for item in config["components"]}
    settings = {name: item["settings"] for name, item in parts.items()}
    variant = getattr(request, "param", "bundled")
    raw_corpus, = config["external_corpora"]
    assert raw_corpus["corpus_id"] == "dns_challenge_2020"
    raw_path = project / raw_corpus["path"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.symlink_to(corpus, target_is_directory=True)
    if variant == "external":
        settings["dataset"].pop("recipe_path")
        settings["dataset"].pop("recipe_sha256")
        settings["dataset"]["snapshot_hash"] = json.loads((snapshot / "manifest.json").read_bytes())["snapshot_hash"]
        snapshot_path = project / "data/corpora/tf_locoformer_dns_snapshot"
        snapshot_path.symlink_to(snapshot, target_is_directory=True)
        config["external_corpora"].append({"corpus_id": snapshot_path.name,
                                          "path": snapshot_path.relative_to(project).as_posix()})
    else:
        bundled = project / settings["dataset"]["recipe_path"]
        shutil.copytree(recipe_manifest.parent, bundled.parent)
        settings["dataset"]["recipe_sha256"] = sha256(bundled.read_bytes()).hexdigest()
    settings["dataset"].update(
        train_limit=4, valid_limit=2, chunk_length=512, shift_ratio=1.0,
        num_samples_per_epoch=4, recipe_world_size=2,
    )
    settings["model"]["architecture"].update(
        n_fft=64, hop_length=32, n_layers=1, emb_dim=16,
        attention_dim=16, n_heads=2, ffn_hidden_dim=[16, 16], dropout=0.125,
    )
    settings["trainer"].update(device="cpu", max_epochs=1, warmup_steps=4)
    if variant == "configured":
        _configure_alternate_components(project, parts)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")

    stores = PROJECT / "data/mock/store"
    stores.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stores, prefix="tf-locoformer-") as owned:
        store = Store(owned)

        def run(args):
            run_id = store.start(request_id=uuid4().hex, project_root=project, **args).payload["run_id"]
            status = store.wait(request_id=uuid4().hex, run_id=run_id, timeout=180).payload
            if status["deadline_reached"]:
                store.stop(request_id=uuid4().hex, run_id=run_id)
                store.wait(request_id=uuid4().hex, run_id=run_id, timeout=20)
            if status["state"] != "succeeded":
                logs = store.read(record="logs", run_id=run_id).payload["logs"]
                stderr = next((row for row in logs if row["name"] == "stderr"), None)
                if stderr is not None:
                    result = store.read(record="log", log_id=stderr["log_id"])
                    pytest.fail(f"{status}\n{result.blobs[stderr['digest']].decode(errors='replace')}")
                pytest.fail(str(status))
            return run_id

        def train(*, world_size, max_steps=None, max_epochs=1, resume=None, evaluate_after=False):
            args = deepcopy(config)
            trainer = next(item["settings"] for item in args["components"] if item["name"] == "trainer")
            trainer.update(world_size=world_size, max_epochs=max_epochs)
            if max_steps is not None:
                trainer["max_steps"] = max_steps
            if resume is not None:
                args.update(origin_run_id=resume["run_id"], link_kind="continuation",
                            link_checkpoint_id=resume["checkpoint_id"])
            if evaluate_after:
                args["plan"] = "train_then_evaluate"
                args["components"].append(deepcopy(evaluator))
                trainer["final_evaluators"] = [evaluator["name"]]
            return run(args)

        def evaluate(checkpoint):
            args = deepcopy(evaluation_config)
            args["external_corpora"] = deepcopy(config["external_corpora"])
            args["components"] = [deepcopy(parts.get(item["name"], item)) for item in args["components"]]
            args["evaluation_input"] = {"input_kind": "checkpoint", "input_checkpoint_id": checkpoint}
            return run(args)

        try:
            yield store, train, evaluate, ids["valid"][:2]
        finally:
            shutdown(owned)
            shutil.rmtree(store_work_directory(owned), ignore_errors=True)


def _checkpoint(store, run_id):
    latest = store.read(record="checkpoints", run_id=run_id).payload["checkpoints"][-1]
    return store.read(record="checkpoint", checkpoint_id=latest["checkpoint_id"])


def _weights(point):
    states = decode_states(point.blobs[point.payload["state_digest"]])
    return torch.load(BytesIO(states["models"]["model"]), weights_only=True, map_location="cpu")


def _validations(store, run_id, validation_ids):
    evaluations = store.read(record="evaluations", run_id=run_id).payload["evaluations"]
    return tuple(_validation(store, row["evaluation_id"], validation_ids) for row in evaluations)


def _validation(store, evaluation_id, validation_ids):
    evaluation = store.read(record="evaluation", evaluation_id=evaluation_id).payload
    checkpoint = store.read(record="checkpoint", checkpoint_id=evaluation["input_checkpoint_id"]).payload
    assert checkpoint["progress"]["phase"] == "validation"
    aggregate, = evaluation["aggregates"]
    call = store.read(record="evaluation_call", evaluation_call_id=aggregate["evaluation_call_id"]).payload
    assert call["outcome"] == "returned"
    measurements = {(row["version_id"], row["sample_id"]): row["value"] for row in evaluation["measurements"]}
    assert {sample_id for _, sample_id in measurements} == set(validation_ids)
    assert all(row["evaluation_call_id"] == call["evaluation_call_id"] for row in evaluation["measurements"])
    aggregate_inputs = {
        (item["measurement_evaluation_id"], item["version_id"], item["sample_id"])
        for item in aggregate["aggregate_inputs"]
    }
    assert aggregate_inputs == {
        (evaluation["evaluation_id"], version_id, sample_id) for version_id, sample_id in measurements
    }
    metrics = aggregate["value"]
    assert metrics["split"] == "valid"
    assert metrics["count"] == sum(len(value["chunks"]) for value in measurements.values())
    for value in (metrics, *measurements.values()):
        assert math.isfinite(value["loss"]) and math.isfinite(value["si_snr"])
    for measurement in measurements.values():
        assert measurement["count"] == len(measurement["chunks"]) > 0
        assert all(math.isfinite(chunk["loss"]) and math.isfinite(chunk["si_snr"]) for chunk in measurement["chunks"])
    return checkpoint["checkpoint_id"], metrics, measurements


@pytest.mark.parametrize("experiment", ["bundled", "external"], indirect=True)
def test_single_process_updates_and_validates(experiment):
    from methods.grad_match.tf_locoformer.v1.export import averaged_weights, selected_checkpoints

    store, train, evaluate, validation_ids = experiment
    run = train(world_size=1)
    point = _checkpoint(store, run)
    usages = store.read(record="usages", run_id=run).payload["usages"]
    assert {row["process"] for row in usages} == {0}
    training = [row for row in usages if row["conditions"]["stage"] == "train"]
    assert len(training) == point.payload["progress"]["step"] * 4 > 0
    version = store.read(record="version", version_id=training[0]["version_id"]).payload
    if "recipe_sha256" in version["criteria"]:
        assert [item["corpus_id"] for item in version["version_inputs"]] == ["dns_challenge_2020"]
        for sample in version["samples"]:
            assert [item["external_sample_id"] for item in sample["sample_inputs"]] == [
                "datasets/clean/raw_clean.wav", "datasets/noise/raw_noise.wav",
            ]
    assert point.payload["progress"]["phase"] == "epoch_end"
    assert point.payload["checkpoint_extents"] == [{"checkpoint_id": point.payload["checkpoint_id"],
                                                     "process": 0, "end_position": len(usages)}]
    validation, = _validations(store, run, validation_ids)
    validated, _, measurements = validation
    assert {version_id for version_id, _ in measurements} == {version["version_id"]}
    # Both evaluations use the same checkpoint, micro-batches and CPU precision.
    assert _validations(store, evaluate(validated), validation_ids) == (validation,)
    selected = selected_checkpoints(store, run, nbest=5)
    assert selected == [validated]
    torch.testing.assert_close(averaged_weights(store, selected), _weights(point), rtol=0, atol=0)


def test_export_counts_a_checkpoint_once_after_train_then_evaluate(experiment):
    from methods.grad_match.tf_locoformer.v1.export import selected_checkpoints

    store, train, _, validation_ids = experiment
    run = train(world_size=1, evaluate_after=True)
    during_training, after_training = _validations(store, run, validation_ids)
    assert during_training == after_training
    assert selected_checkpoints(store, run, nbest=2) == [during_training[0]]


def test_continuation_from_earlier_epoch_inherits_only_used_validation_history(experiment):
    from methods.grad_match.tf_locoformer.v1.export import selected_checkpoints

    store, train, _, validation_ids = experiment
    uninterrupted = train(world_size=1, max_epochs=2)
    boundary = next(
        point for point in store.read(record="checkpoints", run_id=uninterrupted).payload["checkpoints"]
        if point["progress"]["epoch"] == 1 and point["progress"]["phase"] == "epoch_end"
    )
    resumed = train(world_size=1, max_epochs=2, resume=boundary)
    sibling = train(world_size=1, max_epochs=2, resume=boundary)

    first, later = _validations(store, uninterrupted, validation_ids)
    continued, = _validations(store, resumed, validation_ids)
    alternate, = _validations(store, sibling, validation_ids)
    assert continued[1:] == later[1:] == alternate[1:]
    usable = sorted((first, continued), key=lambda row: (row[1]["loss"], row[0]))
    assert selected_checkpoints(store, resumed, nbest=2) == [row[0] for row in usable]
    assert selected_checkpoints(store, resumed, nbest=3) == [usable[0][0]]


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
                    reason="requires PyTorch Gloo")
@pytest.mark.parametrize("experiment", ["configured"], indirect=True)
def test_ddp_continuation_replays_updates_and_validation(experiment):
    store, train, evaluate, validation_ids = experiment
    original = train(world_size=2)
    capped = train(world_size=2, max_steps=1)
    boundary = _checkpoint(store, capped).payload
    assert boundary["progress"]["step"] == 1 and boundary["progress"]["phase"] == "train"
    resumed = train(world_size=2, resume=boundary)

    def used_chunks(run_id, rank):
        usages = store.read(record="usages", run_id=run_id, process=rank).payload["usages"]
        assert usages
        assert [row["position"] for row in usages] == list(range(1, len(usages) + 1))
        return [(row["version_id"], row["sample_id"], row["conditions"]) for row in usages
                if row["conditions"]["stage"] == "train"]

    for rank in (0, 1):
        before = used_chunks(capped, rank)
        assert len(before) == 2  # Four chunks per optimizer update, split across two ranks.
        actual = used_chunks(original, rank)
        assert before + used_chunks(resumed, rank) == actual
        for _, _, conditions in actual:
            assert conditions["transform"] == {
                "component_name": "transform",
                "conditions": {"start": conditions["start"], "stop": conditions["stop"], "gain": 0.5},
            }
    validation, = _validations(store, original, validation_ids)
    continued_validation, = _validations(store, resumed, validation_ids)
    assert continued_validation[1:] == validation[1:]
    assert _validations(store, evaluate(validation[0]), validation_ids) == (validation,)
    validation_chunks = [chunk for row in validation[2].values() for chunk in row["chunks"]]
    assert {chunk["rank"] for chunk in validation_chunks} == {0, 1}
    assert all(chunk["transform"]["conditions"]["gain"] == 0.5 for chunk in validation_chunks)

    expected, actual = _checkpoint(store, original), _checkpoint(store, resumed)
    assert actual.payload["progress"] == expected.payload["progress"]
    models = [_weights(actual), _weights(expected)]
    initial_id = store.read(record="checkpoints", run_id=original, limit=1).payload["checkpoints"][0]["checkpoint_id"]
    initial = store.read(record="checkpoint", checkpoint_id=initial_id)
    assert _weights(initial)["gain"].item() == 0.75
    assert models[0]["gain"].item() != 0.75
    assert all(torch.isfinite(value).all() for state in models for value in state.values())
    torch.testing.assert_close(*models, rtol=0, atol=0)
