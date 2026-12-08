"""VoiceBank data, a GAN update and WER through the public Store entry point."""

import hashlib
import json
import shutil
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from speech_numeric_assertions import assert_finite, assert_finite_close

from automl.experiment import Store
from automl.paths import store_work_directory
from methods.asr_guided_se.v1.model import SpeechEnhancementModel, load_tensors


_SOURCE = Path(__file__).resolve().parents[2]
_PREFIX = "methods.asr_guided_se.v1"
_RECOGNIZER = """from types import SimpleNamespace
from methods.asr_guided_se.v1.model import SpeechEnhancementModel


class FixedTextModel(SpeechEnhancementModel):
    def recognizer(self, *, device=None):
        if device is not None:
            self.generator.to(device)
        return self

    def recognize(self, waveform, lengths):
        assert waveform.shape == (1, lengths.item()) and lengths.item() == 2048
        return [SimpleNamespace(text="cat")]
"""


@pytest.fixture
def speech_project(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    project = tmp_path / "project"
    for package in ("methods", "corpora"):
        shutil.copytree(_SOURCE / "src" / package, project / "src" / package,
                        ignore=shutil.ignore_patterns("__pycache__"))
    (project / "src/speech_fixture.py").write_text(_RECOGNIZER)
    links = project / "data/corpora"
    links.mkdir(parents=True)
    sources, corpora = {}, []
    signal = np.arange(6144) / 48000
    for kind, folder, corpus_id, waveform in (
        ("speech", "VCTK", "vctk_0_80", .25 * np.sin(2 * np.pi * 440 * signal)),
        ("noise", "Babble", "babble", .125 * np.cos(2 * np.pi * 110 * signal)),
    ):
        directory = tmp_path / folder
        directory.mkdir()
        clip = directory / "clip.wav"
        sf.write(clip, waveform, 48000, subtype="PCM_16")
        (links / corpus_id).symlink_to(directory, target_is_directory=True)
        corpora.append({"corpus_id": corpus_id, "path": f"data/corpora/{corpus_id}"})
        sources[kind] = {
            "asset": f"corpora/{folder}/clip.wav", "start": 0, "end": 6144, "channel": 0,
            "sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
        }
    recipe = project / "recipes/fixture.jsonl"
    recipe.parent.mkdir()
    with recipe.open("w") as stream:
        for uid, split in (("train-b", "train"), ("test", "test"), ("train-a", "train")):
            stream.write(json.dumps({
                "id": uid, "split": split, "transcript": "big cat", "sources": sources,
                "clean_gain": 1, "noise_gain": 1, "clean_scale": 1,
            }) + "\n")

    def component(name, role, class_name, **settings):
        return {"name": name, "role": role, "class_name": class_name, "settings": settings}

    config = {"plan": "train_then_evaluate", "external_corpora": corpora, "components": [
        component("dataset", "data", _PREFIX + ".data.VoiceBankPairs",
                  recipe="recipes/fixture.jsonl", snr_shift_db=-3),
        component("wave_crop", "transform", _PREFIX + ".data.WaveCrop", window=2048, seed=7),
        component("model", "model", "speech_fixture.FixedTextModel", architecture={
            "hid_feature": 4, "num_tfmamba": 0, "mrd_channels": 3, "cqt_channels": 4, "cqt_hops": [128],
            "cqt_octaves": [2], "cqt_bins_per_octave": [12],
        }),
        component("trainer", "trainer", _PREFIX + ".trainer.GuidedSEMambaPPTrainer",
                  epochs=1, batch_size=1, device="cpu", selection_metric="wer", evaluators=["validation"]),
        component("validation", "evaluator", _PREFIX + ".evaluation.WordErrorRate",
                  split="test", test_material=True, device="cpu"),
    ]}
    return project, config, sources


def _run(directory, project, request_id, config, *, expected="succeeded"):
    store = Store(directory)
    run_id = store.start(project_root=project, request_id=request_id, **config).payload["run_id"]
    status = store.wait(run_id=run_id, request_id=request_id + "-wait", timeout=90).payload
    reading = Store(directory, read_only=True)
    if status["state"] != expected:
        logs = reading.read(record="logs", run_id=run_id).payload["logs"]
        stderr = next((log for log in logs if log["name"] == "stderr"), None)
        detail = reading.read(record="log", log_id=stderr["log_id"]).blobs[stderr["digest"]] if stderr else None
        pytest.fail(f"Speech run ended as {status!r}\n{detail.decode(errors='replace') if detail else ''}")
    return run_id, status


def _checkpoint(store, run, *, step=None):
    checkpoints = store.read(record="checkpoints", run_id=run).payload["checkpoints"]
    checkpoint, = (point for point in checkpoints if step is None or point["progress"]["step"] == step)
    return store.read(record="checkpoint", checkpoint_id=checkpoint["checkpoint_id"])


def _optimizer_step(checkpoint):
    state = load_tensors(checkpoint.blobs[checkpoint.payload["state_digest"]])
    training = load_tensors(state["training"])
    steps = {entry["step"].item() for entry in training["optim_g"]["state"].values()}
    return max(steps)


def _train_only(config, *, trainer_class=None, **settings):
    training = deepcopy(config)
    training["plan"] = "train"
    training["components"] = [item for item in training["components"] if item["role"] != "evaluator"]
    trainer = next(item for item in training["components"] if item["role"] == "trainer")
    if trainer_class is not None:
        trainer["class_name"] = trainer_class
    trainer["settings"] |= {"evaluators": None, "selection_metric": None, **settings}
    return training


def _continue(config, origin, checkpoint):
    return {**config, "origin_run_id": origin, "link_kind": "continuation",
            "link_checkpoint_id": checkpoint.payload["checkpoint_id"]}


def _states(checkpoint):
    snapshot = load_tensors(checkpoint.blobs[checkpoint.payload["state_digest"]])
    return load_tensors(snapshot["model"]), load_tensors(snapshot["training"])


def _read_log(reader, run, name):
    logs = reader.read(record="logs", run_id=run).payload["logs"]
    log, = (item for item in logs if item["name"] == name)
    return json.loads(reader.read(record="log", log_id=log["log_id"]).blobs[log["digest"]])


def test_speech_continuation_restores_crop_state_and_named_adamw_slots(speech_project, store_directory):
    project, config, _ = speech_project
    with (project / "src/speech_fixture.py").open("a") as stream:
        stream.write("""
from methods.asr_guided_se.v1.data import WaveCrop


class StatefulCrop(WaveCrop):
    stateful = True
    count = 0

    def apply(self, data, *, reproduction=None):
        seed = self.seed
        self.seed += self.count
        try:
            result = super().apply(data, reproduction=reproduction)
        finally:
            self.seed = seed
        if reproduction is None:
            self.count += 1
        return result

    def export_state(self):
        return {"calls": self.count}

    def import_state(self, state):
        if set(state) != {"calls"} or type(state["calls"]) is not int or state["calls"] < 0:
            raise ValueError("Invalid crop count")
        self.count = state["calls"]


class ReorderedModel(FixedTextModel):
    def __init__(self, settings):
        super().__init__(settings)
        modules = self.generator.generator.phase_decoder._modules
        modules["phase_conv_r"] = modules.pop("phase_conv_r")
""")
    crop = next(item for item in config["components"] if item["name"] == "wave_crop")
    crop["class_name"] = "speech_fixture.StatefulCrop"
    crop["settings"]["window"] = 1536
    reference, _ = _run(store_directory, project, "with-stateful-crop", _train_only(config))
    first, _ = _run(store_directory, project, "stateful-crop-partial", _train_only(config, max_steps=1))
    reader = Store(store_directory, read_only=True)
    point = _checkpoint(reader, first)
    before_model, before_training = _states(point)
    assert before_training["transform_states"] == {"wave_crop": {"calls": 1}}
    continuation = _continue(_train_only(config), first, point)
    model = next(item for item in continuation["components"] if item["name"] == "model")
    model["class_name"] = "speech_fixture.ReorderedModel"
    continued, _ = _run(store_directory, project, "crop-and-reordered-model", continuation)
    assert _read_log(reader, continued, "training_conditions")["optimizer_parameter_matching"] == {
        "optim_g": ["name"], "optim_d": ["name"],
    }

    def used(run):
        rows = reader.read(record="usages", run_id=run).payload["usages"]
        return [(item["sample_id"], item["conditions"]["crop"]) for item in rows]

    assert used(first) + used(continued) == used(reference)
    next_point = _checkpoint(reader, continued)
    assert next_point.payload["checkpoint_extents"][0]["end_position"] == 1
    expected_models, expected = _states(_checkpoint(reader, reference))
    actual_models, actual = _states(next_point)
    assert actual["transform_states"] == expected["transform_states"] == {"wave_crop": {"calls": 2}}
    assert list(before_model["generator"]) != list(actual_models["generator"])
    assert_finite_close(actual_models, expected_models, atol=0, rtol=0)

    def slots(optimizer):
        return {
            name: optimizer["state"][index]
            for group in optimizer["param_groups"]
            for name, index in zip(group["param_names"], group["params"], strict=True)
            if index in optimizer["state"]
        }

    for key in ("optim_g", "optim_d"):
        assert_finite_close(slots(actual[key]), slots(expected[key]), atol=0, rtol=0)


def test_speech_rejects_negative_second_moment_at_save_and_restore(speech_project, store_directory):
    project, config, _ = speech_project
    with (project / "src/speech_fixture.py").open("a") as stream:
        stream.write("""
from methods.asr_guided_se.v1.model import load_tensors, save_tensors
from methods.asr_guided_se.v1.trainer import GuidedSEMambaPPTrainer


def invalidate(optimizer_state):
    next(iter(optimizer_state.values()))["exp_avg_sq"].fill_(-1)


class FaultDuringTraining(GuidedSEMambaPPTrainer):
    def _step(self, cropped, update):
        metrics = super()._step(cropped, update)
        invalidate(update.optim_g.state)
        return metrics


class ImportedState(GuidedSEMambaPPTrainer):
    def _training_state(self, *args, **kwargs):
        state = load_tensors(super()._training_state(*args, **kwargs))
        del state["optim_g"]["param_groups"][0]["param_names"]
        invalidate(state["optim_g"]["state"])
        return save_tensors(state)
""")
    reader = Store(store_directory, read_only=True)
    run, status = _run(store_directory, project, "bad-second-moment", _train_only(
        config, trainer_class="speech_fixture.FaultDuringTraining", max_steps=1,
    ), expected="failed")
    assert "optim_g exp_avg_sq must be nonnegative" in status["stages"][0]["reason"]
    assert reader.read(record="checkpoints", run_id=run).payload["checkpoints"] == []
    assert len(reader.read(record="usages", run_id=run).payload["usages"]) == 1

    imported, _ = _run(store_directory, project, "import-invalid-state", _train_only(
        config, trainer_class="speech_fixture.ImportedState", max_steps=1,
    ))
    point = _checkpoint(reader, imported)
    assert any((slot["exp_avg_sq"] == -1).all() for slot in _states(point)[1]["optim_g"]["state"].values())
    resumed, status = _run(store_directory, project, "reject-invalid-continuation", _continue(
        _train_only(config, resume_optimizer_matching="allow_legacy_position"), imported, point,
    ), expected="failed")
    assert "optim_g exp_avg_sq must be nonnegative" in status["stages"][0]["reason"]
    assert reader.read(record="usages", run_id=resumed).payload["usages"] == []
    assert reader.read(record="checkpoints", run_id=resumed).payload["checkpoints"] == []


def test_speech_epoch_validation_does_not_claim_post_evaluation_ordinal(speech_project, store_directory):
    project, config, _ = speech_project
    trainer = next(item for item in config["components"] if item["name"] == "trainer")
    validation = next(item for item in config["components"] if item["name"] == "validation")
    post = deepcopy(validation)
    post["name"] = "post"
    post["settings"].update(ordinal=3, test_material=False)
    trainer["settings"]["evaluators"] = ["post"]
    config["components"].append(post)

    run, _ = _run(store_directory, project, "validation-and-post-ordinal", config)
    reader = Store(store_directory, read_only=True)
    point = _checkpoint(reader, run)
    calls = reader.read(record="evaluation_calls", run_id=run).payload["evaluation_calls"]
    assert [(call["stage"], call["outcome"]) for call in calls] == [("train", "returned"), ("evaluate", "returned")]
    evaluations = reader.read(record="evaluations", run_id=run).payload["evaluations"]
    assert len(evaluations) == 2
    assert evaluations[0]["ordinal"] != 3
    assert evaluations[1]["ordinal"] == 3
    for row, call, material in zip(evaluations, calls, (True, False), strict=True):
        assert row["input_checkpoint_id"] == point.payload["checkpoint_id"]
        evaluation = reader.read(record="evaluation", evaluation_id=row["evaluation_id"]).payload
        aggregate, = evaluation["aggregates"]
        measurement, = evaluation["measurements"]
        assert aggregate["evaluation_call_id"] == measurement["evaluation_call_id"] == call["evaluation_call_id"]
        assert aggregate["value"]["test_material"] is material
        assert aggregate["value"]["wer"] == .5


def test_speech_empty_wer_has_no_completed_aggregate(speech_project, store_directory):
    project, config, _ = speech_project
    with (project / "src/speech_fixture.py").open("a") as stream:
        stream.write("""
from methods.asr_guided_se.v1.data import VoiceBankPairs


class EmptyEvaluationPairs(VoiceBankPairs):
    def open_for_run(self, component_name):
        version, pairs = super().open_for_run(component_name)
        sample_ids = pairs.sample_ids
        pairs.sample_ids = lambda split: [] if split == "empty" else sample_ids(split)
        return version, pairs
""")
    dataset = next(item for item in config["components"] if item["name"] == "dataset")
    dataset["class_name"] = "speech_fixture.EmptyEvaluationPairs"
    trainer = next(item for item in config["components"] if item["name"] == "trainer")
    trainer["settings"]["selection_metric"] = None
    validation = next(item for item in config["components"] if item["name"] == "validation")
    validation["settings"]["split"] = "empty"

    run, status = _run(store_directory, project, "empty-wer", config, expected="failed")
    assert status["stages"][0] == {"kind": "train", "state": "succeeded"}
    assert status["stages"][1]["reason"] == "WER requires at least one utterance in split 'empty'"
    reader = Store(store_directory, read_only=True)
    calls = reader.read(record="evaluation_calls", run_id=run).payload["evaluation_calls"]
    assert [(call["stage"], call["outcome"]) for call in calls] == [("train", "raised"), ("evaluate", "raised")]
    rows = reader.read(record="evaluations", run_id=run).payload["evaluations"]
    assert len(rows) == 2
    for row in rows:
        evaluation = reader.read(record="evaluation", evaluation_id=row["evaluation_id"]).payload
        assert evaluation["measurements"] == evaluation["aggregates"] == []
        evaluation_id = row["evaluation_id"]
        assert _read_log(reader, run, f"evaluation_targets-{evaluation_id}")["target_count"] == 0
        assert _read_log(reader, run, f"wer_processed-{evaluation_id}") == {"utterances": 0}


def test_speech_continuation_finishes_original_order_after_stop_and_seed_change(speech_project, store_directory):
    project, config, _ = speech_project
    recipe = project / "recipes/fixture.jsonl"
    row = json.loads(recipe.read_text().splitlines()[0])
    with recipe.open("a") as stream:
        stream.write(json.dumps({**row, "id": "train-c", "noise_gain": 1.5}) + "\n")
    with (project / "src/speech_fixture.py").open("a") as stream:
        stream.write("""

import time
from automl import runtime
from methods.asr_guided_se.v1.trainer import GuidedSEMambaPPTrainer


class PauseAfterUpdate(GuidedSEMambaPPTrainer):
    def _step(self, cropped, update):
        metrics = super()._step(cropped, update)
        runtime.record_log("pause_after_update", b"{}")
        until = time.monotonic() + 60
        while not runtime.stop_requested():
            if time.monotonic() >= until:
                raise TimeoutError("The test did not request a stop")
            time.sleep(.01)
        return metrics
""")
    project_config = _train_only(config, seed=1, batch_size=2, epochs=2, max_steps=3)
    reference, _ = _run(store_directory, project, "continuous", project_config)

    store = Store(store_directory)
    reader = Store(store_directory, read_only=True)
    first = store.start(
        project_root=project, request_id="start-to-stop",
        **_train_only(config, trainer_class="speech_fixture.PauseAfterUpdate", seed=1, batch_size=2),
    ).payload["run_id"]
    until = time.monotonic() + 90
    while True:
        if any(log["name"] == "pause_after_update" for log in reader.read(record="logs", run_id=first).payload["logs"]):
            break
        state = reader.status(run_id=first).payload["state"]
        assert state in {"accepted", "running"} and time.monotonic() < until
        time.sleep(.05)
    store.stop(run_id=first, request_id="stop-after-update")
    assert store.wait(run_id=first, request_id="stopped", timeout=30).payload["state"] == "interrupted"
    point = _checkpoint(reader, first)
    assert point.payload["progress"] == {"epoch": 0, "offset": 2, "step": 1}

    resumed, _ = _run(store_directory, project, "changed-shuffle-seed", _continue(
        _train_only(config, seed=7, batch_size=2, epochs=2, max_steps=3), first, point,
    ))

    def used(run, epoch):
        return [usage["sample_id"] for usage in reader.read(record="usages", run_id=run).payload["usages"]
                if usage["conditions"]["epoch"] == epoch]

    original_order = used(reference, 0)
    assert len(original_order) == 3 and set(original_order) == {"train-a", "train-b", "train-c"}
    assert _states(point)[1]["epoch_order"] == original_order
    assert used(first, 0) + used(resumed, 0) == original_order
    # The second epoch starts with a different batch order under seed 7.
    assert used(reference, 1) == ["train-a", "train-b"]
    assert used(resumed, 1) == ["train-b", "train-a"]
    old_end = _checkpoint(reader, reference, step=2)
    new_end = _checkpoint(reader, resumed, step=2)
    assert new_end.payload["state_digest"] == old_end.payload["state_digest"]
    assert _states(new_end)[1]["epoch_order"] is None


def test_speech_continuation_learning_rate_override_keeps_adamw_history(speech_project, store_directory):
    project, config, _ = speech_project
    with (project / "src/speech_fixture.py").open("a") as stream:
        stream.write("""
from methods.asr_guided_se.v1.model import load_tensors, save_tensors
from methods.asr_guided_se.v1.trainer import GuidedSEMambaPPTrainer


class LegacyOptimizerState(GuidedSEMambaPPTrainer):
    def _training_state(self, *args, **kwargs):
        state = load_tensors(super()._training_state(*args, **kwargs))
        for key in ("optim_g", "optim_d"):
            for group in state[key]["param_groups"]:
                del group["param_names"]
        return save_tensors(state)
""")
    reader = Store(store_directory, read_only=True)
    first, _ = _run(store_directory, project, "lr-origin", _train_only(
        config, max_steps=1, gamma=.8, trainer_class="speech_fixture.LegacyOptimizerState",
    ))
    point = _checkpoint(reader, first)
    refused, status = _run(store_directory, project, "unnamed-without-policy", _continue(
        _train_only(config), first, point,
    ), expected="failed")
    assert "resume_optimizer_matching=allow_legacy_position" in status["stages"][0]["reason"]
    assert reader.read(record="usages", run_id=refused).payload["usages"] == []
    assert reader.read(record="checkpoints", run_id=refused).payload["checkpoints"] == []

    compatibility = {"learning_rate": .02, "gamma": .5, "resume_optimizer_matching": "allow_legacy_position"}
    restored, _ = _run(store_directory, project, "lr-restore", _continue(
        _train_only(config, **compatibility), first, point,
    ))
    changed, _ = _run(store_directory, project, "lr-override", _continue(
        _train_only(config, resume_lr="override", **compatibility), first, point,
    ))
    original_model, original = _states(point)
    restored_model, saved = _states(_checkpoint(reader, restored))
    changed_model, effective = _states(_checkpoint(reader, changed))
    for run, policy, rate, gamma in ((restored, "restore", .0002, .8), (changed, "override", .02, .5)):
        expected = {name: {"learning_rates": [rate], "gamma": gamma} for name in ("generator", "discriminators")}
        assert _read_log(reader, run, "training_conditions") == {
            "resume_lr": policy, "optimizer_settings": expected,
            "resume_optimizer_matching": "allow_legacy_position",
            "optimizer_parameter_matching": {"optim_g": ["position"], "optim_d": ["position"]},
        }
        trainer, = (component for component in reader.read(record="run", run_id=run).payload["components"]
                    if component["role"] == "trainer")
        assert trainer["settings"]["resume_optimizer_matching"] == "allow_legacy_position"
        assert _read_log(reader, run, "training_progress-2")["optimizer_settings"] == expected
    for optimizer_key, scheduler_key in (("optim_g", "scheduler_g"), ("optim_d", "scheduler_d")):
        for state, rate, gamma in ((saved, .0002, .8), (effective, .02, .5)):
            assert state[optimizer_key]["param_groups"][0]["lr"] == rate * gamma
            assert state[scheduler_key]["gamma"] == gamma
            assert state[scheduler_key]["_last_lr"] == [rate * gamma]
            assert state[scheduler_key]["last_epoch"] == original[scheduler_key]["last_epoch"] + 1
            assert max(entry["step"].item() for entry in state[optimizer_key]["state"].values()) == 2

    # The discriminator updates first with the same inputs and starting model.
    # Its moments therefore agree after both continuations despite different rates.
    assert_finite_close(effective["optim_d"]["state"], saved["optim_d"]["state"], rtol=0, atol=0)

    settings = next(item["settings"] for item in config["components"] if item["role"] == "model")
    model = SpeechEnhancementModel(settings)
    parameter_name, _ = next(iter(model.mrd.named_parameters()))
    group = effective["optim_d"]["param_groups"][0]
    moment = effective["optim_d"]["state"][group["params"][0]]
    start = original_model["mrd"][parameter_name].double()
    beta1, beta2 = group["betas"]
    step = moment["step"].item()
    numerator = moment["exp_avg"].double() / (1 - beta1**step)
    denominator = (moment["exp_avg_sq"].double() / (1 - beta2**step)).sqrt() + group["eps"]
    expected_weight = start * (1 - .02 * group["weight_decay"]) - .02 * numerator / denominator
    actual_weight = changed_model["mrd"][parameter_name].double()
    assert_finite_close(actual_weight, expected_weight, atol=5e-8, rtol=2e-6)
    assert not torch.equal(actual_weight, restored_model["mrd"][parameter_name].double())


def test_speech_store_refuses_checkpoint_after_scheduler_overflow(speech_project, store_directory):
    project, config, _ = speech_project
    run, status = _run(store_directory, project, "scheduler-overflow", _train_only(
        config, learning_rate=2., gamma=1.79e308, grad_clip=.5, save_every=1,
    ), expected="failed")
    assert "Non-finite checkpoint value training.scheduler_g._last_lr[0]" in status["stages"][0]["reason"]
    reader = Store(store_directory, read_only=True)
    point = _checkpoint(reader, run)
    assert point.payload["progress"] == {"epoch": 0, "offset": 1, "step": 1}
    assert _optimizer_step(point) == 1
    assert_finite(_states(point)[1]["optim_g"]["param_groups"][0]["lr"])
    recovered, _ = _run(store_directory, project, "recover-before-overflow", _continue(
        _train_only(config, gamma=.8, resume_lr="override"), run, point,
    ))
    assert _optimizer_step(_checkpoint(reader, recovered)) == 2


def test_speech_store_refuses_overflowing_adamw_moments(speech_project, store_directory):
    project, config, _ = speech_project
    with (project / "src/speech_fixture.py").open("a") as stream:
        stream.write("""

from methods.asr_guided_se.v1.trainer import GuidedSEMambaPPTrainer


class LargeGradientTrainer(GuidedSEMambaPPTrainer):
    def _build_update(self, model, *args, **kwargs):
        next(model.generator.parameters()).register_hook(lambda gradient: gradient.new_full(gradient.shape, 1e30))
        return super()._build_update(model, *args, **kwargs)
""")
    run, status = _run(store_directory, project, "moment-overflow", _train_only(
        config, trainer_class="speech_fixture.LargeGradientTrainer", batch_size=2,
    ), expected="failed")
    assert "Non-finite checkpoint tensor training.optim_g.state" in status["stages"][0]["reason"]
    assert ".exp_avg_sq" in status["stages"][0]["reason"]
    reader = Store(store_directory, read_only=True)
    assert reader.read(record="checkpoints", run_id=run).payload["checkpoints"] == []


def test_speech_store_records_samples_and_measures_the_selected_checkpoint(speech_project, store_directory, request):
    project, config, sources = speech_project
    reader = Store(store_directory, read_only=True)
    run, status = _run(store_directory, project, "train-and-evaluate", config)
    assert status["stages"] == [
        {"kind": "train", "state": "succeeded"}, {"kind": "evaluate", "state": "succeeded"},
    ]

    checkpoint = _checkpoint(reader, run)
    checkpoint_id = checkpoint.payload["checkpoint_id"]
    assert checkpoint.payload["progress"] == {"step": 2, "epoch": 1, "offset": 0}
    assert checkpoint.payload["checkpoint_extents"][0]["end_position"] == 2
    assert _optimizer_step(checkpoint) == 2
    usages = reader.read(record="usages", run_id=run).payload["usages"]
    assert [usage["position"] for usage in usages] == [1, 2]
    assert {usage["sample_id"] for usage in usages} == {"train-a", "train-b"}
    assert {usage["conditions"]["crop"]["length"] for usage in usages} == {2048}

    version_id = usages[0]["version_id"]
    version = reader.read(record="version", version_id=version_id).payload
    assert version["kind"] == "recipe"
    assert {row["snr_shift_db"] for row in version["recipe"]["pairs"]} == {-3}
    assert version["criteria"] == {"source_checksums": "sha256", "sample_rate": 16000}
    inputs = {item["corpus_id"]: item for item in version["version_inputs"]}
    for kind, corpus_id in (("speech", "vctk_0_80"), ("noise", "babble")):
        files = json.dumps({"clip.wav": sources[kind]["sha256"]}, separators=(",", ":")).encode()
        assert inputs[corpus_id]["corpus_digest"] == hashlib.sha256(files).hexdigest()
    sample = reader.read(record="sample", version_id=version_id, sample_id="test")
    assert not sample.blobs
    assert {item["external_sample_id"] for item in sample.payload["sample_inputs"]} == {"clip.wav"}
    assert len(sample.payload["sample_inputs"]) == 2

    evaluations = reader.read(record="evaluations", run_id=run).payload["evaluations"]
    assert [item["ordinal"] for item in evaluations] == [3, 0]
    for item in evaluations:
        assert item["input_checkpoint_id"] == checkpoint_id
        evaluation = reader.read(record="evaluation", evaluation_id=item["evaluation_id"]).payload
        measurement, = evaluation["measurements"]
        assert measurement["value"] == {
            "hypothesis": "cat", "errors": 1, "words": 2, "inference_mode": "enhance", "split": "test",
        }
        aggregate, = evaluation["aggregates"]
        assert aggregate["value"]["wer"] == .5
        assert aggregate["value"]["test_material"] is True
        assert aggregate["aggregate_inputs"][0]["sample_id"] == "test"
        assert aggregate["aggregate_inputs"][0]["version_id"] == version_id

    def train_config(**settings):
        training = deepcopy(config)
        training["plan"] = "train"
        trainer = next(item for item in training["components"] if item["role"] == "trainer")
        trainer["settings"] |= {"evaluators": None, **settings}
        return training

    moved_recipe = "recipes/relocated.jsonl"
    shutil.copyfile(project / "recipes/fixture.jsonl", project / moved_recipe)
    continuation = train_config(epochs=2, max_steps=3)
    continuation["components"][0]["settings"]["recipe"] = moved_recipe
    resumed, _ = _run(store_directory, project, "continue", {
        **continuation,
        "origin_run_id": run, "link_kind": "continuation", "link_checkpoint_id": checkpoint_id,
    })
    used, = reader.read(record="usages", run_id=resumed).payload["usages"]
    assert used["version_id"] == version_id
    logs = reader.read(record="logs", run_id=resumed).payload["logs"]
    manifest_log_id = next(item["log_id"] for item in logs if item["name"] == "dataset-input-dataset")
    manifest_log = reader.read(record="log", log_id=manifest_log_id)
    logged_input = json.loads(manifest_log.blobs[manifest_log.payload["digest"]])
    assert (logged_input["kind"], logged_input["path"], logged_input["version_id"]) == (
        "snr_recipe", moved_recipe, version_id,
    )
    next_checkpoint = _checkpoint(reader, resumed)
    assert next_checkpoint.payload["progress"] == {"step": 3, "epoch": 1, "offset": 1}
    assert next_checkpoint.payload["checkpoint_extents"][0]["end_position"] == 1
    assert _optimizer_step(next_checkpoint) == 3

    initialized, _ = _run(store_directory, project, "initialize", {
        **train_config(max_steps=1),
        "link_kind": "initialization", "initialization_inputs": [
            {"checkpoint_id": checkpoint_id, "component_name": "model"},
        ],
    })
    new_checkpoint = _checkpoint(reader, initialized)
    assert new_checkpoint.payload["progress"] == {"step": 1, "epoch": 0, "offset": 1}
    assert _optimizer_step(new_checkpoint) == 1

    # Transfer the authoritative files, then evaluate from the saved recipe with
    # no generated manifest or project recipe file.
    copied = store_directory / "copy"
    request.addfinalizer(lambda: shutil.rmtree(store_work_directory(copied), ignore_errors=True))
    copied.mkdir()
    shutil.copyfile(store_directory / "store.sqlite", copied / "store.sqlite")
    shutil.copytree(store_directory / "blobs", copied / "blobs")
    (project / "recipes/fixture.jsonl").unlink()
    (project / moved_recipe).unlink()
    evaluation_only = deepcopy(config)
    evaluation_only["plan"] = "evaluate"
    evaluation_only["evaluation_input"] = {"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id}
    evaluation_only["components"] = [item for item in evaluation_only["components"] if item["role"] != "trainer"]
    evaluation_only["components"][0]["settings"] = {"version_id": version_id}
    copied_run, _ = _run(copied, project, "evaluate-from-recipe", evaluation_only)
    copied_reader = Store(copied, read_only=True)
    latest, = copied_reader.read(record="evaluations", run_id=copied_run).payload["evaluations"]
    assert latest["input_checkpoint_id"] == checkpoint_id
    assert copied_reader.read(record="versions").payload["versions"] == reader.read(record="versions").payload["versions"]


@pytest.mark.parametrize(("metric", "expected"), [("wer", "skipped"), (None, "succeeded")])
def test_speech_store_uses_the_selection_policy_for_a_partial_epoch(speech_project, store_directory, metric, expected):
    project, config, _ = speech_project
    trainer = next(item for item in config["components"] if item["role"] == "trainer")
    trainer["settings"] |= {"max_steps": 1, "selection_metric": metric}
    run, status = _run(store_directory, project, "partial-epoch", config)
    evaluation = status["stages"][1]
    assert evaluation["kind"] == "evaluate" and evaluation["state"] == expected
    reader = Store(store_directory, read_only=True)
    checkpoint = _checkpoint(reader, run).payload
    assert checkpoint["progress"] == {"step": 1, "epoch": 0, "offset": 1}
    evaluations = reader.read(record="evaluations", run_id=run).payload["evaluations"]
    names = {item["name"] for item in reader.read(record="logs", run_id=run).payload["logs"]}
    if metric == "wer":
        assert "completed wer score" in evaluation["reason"]
        assert evaluations == []
        assert "checkpoint_selection" in names and "evaluators" not in names
    else:
        final, = evaluations
        assert final["input_checkpoint_id"] == checkpoint["checkpoint_id"]
        assert "evaluators" in names


def test_public_wer_accepts_short_and_silent_audio_and_keeps_only_completed_measurements(
    speech_project, store_directory,
):
    project, original, _ = speech_project
    training = deepcopy(original)
    training["plan"] = "train"
    training["components"] = [item for item in training["components"] if item["role"] != "evaluator"]
    trainer = next(item for item in training["components"] if item["role"] == "trainer")
    trainer["settings"].pop("evaluators")
    trainer["settings"].update(max_steps=1, selection_metric=None)
    trained, _ = _run(store_directory, project, "waveform-training", training)
    checkpoint_id = _checkpoint(Store(store_directory, read_only=True), trained).payload["checkpoint_id"]

    (project / "src/waveform_fixture.py").write_text('''from types import SimpleNamespace

import torch

from speech_fixture import FixedTextModel


class BoundaryTextModel(FixedTextModel):
    def recognize(self, waveform, lengths):
        assert waveform.shape == (1, lengths.item()) and lengths.item() in (64, 160, 2048)
        return [SimpleNamespace(text="cat" if torch.any(waveform) else "")]


class NonfiniteOutputModel(BoundaryTextModel):
    def enhance(self, waveform, sample_rate=16000):
        result = super().enhance(waveform, sample_rate)
        if waveform.numel() == 2048:
            return torch.full_like(result, float("inf"))
        return result
''')
    corpus = project.parent / "paired"
    corpus.mkdir()
    link = "data/corpora/voicebank_demand"
    (project / link).symlink_to(corpus, target_is_directory=True)
    hashes = {}
    for name, samples in (
        ("silent", np.zeros(64)), ("short", np.linspace(-0.25, 0.25, 160)),
        ("normal", np.linspace(-0.25, 0.25, 2048)), ("invalid", np.full(2048, np.nan)),
    ):
        path = corpus / f"{name}.wav"
        sf.write(path, samples, 16000, subtype="FLOAT")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = "recipes/waveform-pairs.jsonl"
    with (project / manifest).open("w") as stream:
        for sample_id, clean in (("silent", "silent"), ("short", "short"), ("normal", "normal"), ("invalid", "normal")):
            stream.write(json.dumps(dict(
                id=sample_id, split="test", transcript="cat", clean=f"{clean}.wav", noisy=f"{sample_id}.wav",
                clean_sha256=hashes[clean], noisy_sha256=hashes[sample_id],
            )) + "\n")

    evaluation = deepcopy(original)
    evaluation["plan"] = "evaluate"
    evaluation["evaluation_input"] = {"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id}
    evaluation["external_corpora"] = [{"corpus_id": "voicebank_demand", "path": link}]
    evaluation["components"] = [item for item in evaluation["components"] if item["role"] not in ("trainer", "transform")]
    dataset, model, evaluator = evaluation["components"]
    dataset["settings"] = {"manifest": manifest}

    store = Store(store_directory)
    cases = [
        ("control", 3, "BoundaryTextModel", None, ["silent", "short", "normal"]),
        ("invalid-wav", None, "BoundaryTextModel", "invalid: Non-finite values in decoded audio",
         ["silent", "short", "normal"]),
        ("invalid-enhancement", None, "NonfiniteOutputModel", "normal: Non-finite values in WER enhanced waveform",
         ["silent", "short"]),
    ]
    for case, limit, model_class, reason, measured in cases:
        model["class_name"] = f"waveform_fixture.{model_class}"
        evaluator["settings"]["limit"] = limit
        run = store.start(project_root=project, request_id=case, **evaluation).payload["run_id"]
        status = store.wait(run_id=run, request_id=case + "-wait", timeout=90).payload
        reader = Store(store_directory, read_only=True)
        evaluation_info, = reader.read(record="evaluations", run_id=run).payload["evaluations"]
        result = reader.read(record="evaluation", evaluation_id=evaluation_info["evaluation_id"]).payload
        assert {item["sample_id"]: item["value"]["hypothesis"] for item in result["measurements"]} == {
            sample_id: "" if sample_id == "silent" else "cat" for sample_id in measured
        }
        if reason is None:
            assert status["state"] == "succeeded"
            aggregate, = result["aggregates"]
            assert aggregate["value"]["complete"]
            assert aggregate["value"]["wer"] == 1 / 3
            assert {item["sample_id"] for item in aggregate["aggregate_inputs"]} == set(measured)
        else:
            assert status["state"] == "failed"
            assert reason in status["stages"][0]["reason"]
            assert result["aggregates"] == []


def test_voicebank_reads_declared_paths_for_new_repeated_and_held_recipes(speech_project, store_directory):
    project, configuration, _ = speech_project
    (project / "src/corpus_probe.py").write_text('''
import hashlib
import json
from automl import runtime


class Probe:
    def __init__(self, settings):
        pass

    def evaluate(self, components):
        version, dataset = components["dataset"].open_for_run("dataset")
        sample = dataset.get_sample("test")
        hashes = [hashlib.sha256(wave.numpy().tobytes()).hexdigest() for wave in sample.data]
        runtime.record_log("audio", json.dumps({"version": version, "hashes": hashes}).encode())
''', encoding="utf-8")
    original = configuration["external_corpora"]
    alternate = []
    for entry in original:
        target = (project / entry["path"]).resolve(strict=True)
        path = f"data/alternate-{entry['corpus_id']}"
        (project / path).symlink_to(target, target_is_directory=True)
        alternate.append({**entry, "path": path})
    wrong_ids = [{**entry, "corpus_id": "other-" + entry["corpus_id"]} for entry in original]
    swapped = [{**entry, "path": opposite["path"]} for entry, opposite in zip(original, reversed(original))]
    store = Store(store_directory)
    reader = Store(store_directory, read_only=True)

    def probe(key, declarations, *, version=None, error=None):
        dataset = deepcopy(configuration["components"][0])
        if version is not None:
            dataset["settings"] = {"version_id": version}
        run = store.start(
            request_id=key, project_root=project, plan="evaluate", external_corpora=declarations,
            components=[dataset, {"name": "probe", "role": "evaluator", "class_name": "corpus_probe.Probe"}],
            prediction={"component_name": "dataset", "version_id": "probe-input", "sample_id": "input",
                        "split": "test", "content": b"input for runtime evaluation"},
        ).payload["run_id"]
        status = store.wait(request_id=key + "-wait", run_id=run, timeout=90).payload
        logs = reader.read(record="logs", run_id=run).payload["logs"]
        observations = [log for log in logs if log["name"] == "audio"]
        if error is not None:
            assert status["state"] == "failed" and error in status["stages"][0]["reason"]
            assert observations == []
            return
        assert status["state"] == "succeeded", status
        log, = observations
        return json.loads(reader.read(record="log", log_id=log["log_id"]).blobs[log["digest"]])

    probe("new-with-wrong-ids", wrong_ids, error="must declare corpora")
    observed = probe("register-on-alternate-paths", alternate)
    version_id = observed["version"]
    probe("reregister-with-wrong-ids", wrong_ids, error="must declare corpora")
    assert probe("read-stored-recipe", original, version=version_id) == observed
    probe("read-stored-recipe-with-wrong-ids", wrong_ids, version=version_id, error="must declare corpus")
    probe("read-stored-recipe-with-swapped-paths", swapped, version=version_id, error="Audio checksum mismatch")
