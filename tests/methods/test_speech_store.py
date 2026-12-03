"""VoiceBank data, a GAN update and WER through the public Store entry point."""

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import soundfile as sf

from automl.experiment import Store
from automl.paths import store_work_directory
from methods.asr_guided_se.v1.model import load_tensors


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
                  recipe="recipes/fixture.jsonl", snr_shift_db=-3, corpus="data/corpora"),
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


@pytest.fixture
def store_directory():
    parent = _SOURCE / "data/mock/store"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="speech-store-") as directory:
        root = Path(directory)
        try:
            yield root
        finally:
            shutil.rmtree(store_work_directory(root), ignore_errors=True)


def _run(directory, project, request_id, config):
    store = Store(directory)
    run_id = store.start(project_root=project, request_id=request_id, **config).payload["run_id"]
    status = store.wait(run_id=run_id, request_id=request_id + "-wait", timeout=90).payload
    reading = Store(directory, read_only=True)
    if status["state"] != "succeeded":
        logs = reading.read(record="logs", run_id=run_id).payload["logs"]
        stderr = next((log for log in logs if log["name"] == "stderr"), None)
        detail = reading.read(record="log", log_id=stderr["log_id"]).blobs[stderr["digest"]] if stderr else None
        pytest.fail(f"Speech run ended as {status!r}\n{detail.decode(errors='replace') if detail else ''}")
    return run_id, status


def _checkpoint(store, run):
    checkpoint, = store.read(record="checkpoints", run_id=run).payload["checkpoints"]
    return store.read(record="checkpoint", checkpoint_id=checkpoint["checkpoint_id"])


def _optimizer_step(checkpoint):
    state = load_tensors(checkpoint.blobs[checkpoint.payload["state_digest"]])
    training = load_tensors(state["training"])
    steps = {entry["step"].item() for entry in training["optim_g"]["state"].values()}
    return max(steps)


def test_speech_store_records_samples_and_measures_the_selected_checkpoint(speech_project, store_directory):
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
    assert version["recipe"]["generation"]["snr_shift_db"] == -3
    assert version["criteria"]["manifest_sha256"] == version_id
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

    resumed, _ = _run(store_directory, project, "continue", {
        **train_config(epochs=2, max_steps=3),
        "origin_run_id": run, "link_kind": "continuation", "link_checkpoint_id": checkpoint_id,
    })
    next_checkpoint = _checkpoint(reader, resumed)
    assert next_checkpoint.payload["progress"] == {"step": 3, "epoch": 1, "offset": 1}
    assert next_checkpoint.payload["checkpoint_extents"][0]["end_position"] == 1
    assert _optimizer_step(next_checkpoint) == 3

    initialized, _ = _run(store_directory, project, "initialize", {
        **train_config(max_steps=1),
        "link_kind": "initialization", "link_checkpoint_id": checkpoint_id, "initial_components": ["model"],
    })
    new_checkpoint = _checkpoint(reader, initialized)
    assert new_checkpoint.payload["progress"] == {"step": 1, "epoch": 0, "offset": 1}
    assert _optimizer_step(new_checkpoint) == 1

    # Transfer the authoritative files, then evaluate from the saved recipe with
    # no generated manifest or project recipe file.
    copied = store_directory / "copy"
    copied.mkdir()
    shutil.copyfile(store_directory / "store.sqlite", copied / "store.sqlite")
    shutil.copytree(store_directory / "blobs", copied / "blobs")
    (project / "recipes/fixture.jsonl").unlink()
    evaluation_only = deepcopy(config)
    evaluation_only["plan"] = "evaluate"
    evaluation_only["evaluation_input"] = {"input_kind": "checkpoint", "input_checkpoint_id": checkpoint_id}
    evaluation_only["components"] = [item for item in evaluation_only["components"] if item["role"] != "trainer"]
    evaluation_only["components"][0]["settings"] = {"version_id": version_id, "corpus": "data/corpora"}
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
