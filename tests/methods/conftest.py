import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from automl.dataset import Sample
from automl.experiment.config import Components
from automl.experiment.runtime import RunContext
from automl.experiment.store import Store
from automl.paths import store_work_directory
from methods.asr_guided_se.v1 import trainer as speech
from methods.asr_guided_se.v1.evaluation import WordErrorRate
from methods.asr_guided_se.v1.model import SpeechEnhancementModel, load_tensors


@pytest.fixture
def store_directory():
    parent = Path(__file__).resolve().parents[2] / "data/mock/store"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="speech-store-") as directory:
        root = Path(directory)
        try:
            yield root
        finally:
            shutil.rmtree(store_work_directory(root), ignore_errors=True)


class FixedRecognizerGenerator(torch.nn.Module):
    def forward(self, *inputs):
        raise AssertionError("WER must use the model's enhancement inference")

    def enhance(self, noisy, sample_rate):
        assert noisy.ndim == 1 and sample_rate == 16000
        assert not self.training
        return noisy

    def recognizer(self):
        return SimpleNamespace(recognize=self.recognize)

    def recognize(self, waveform, lengths):
        assert waveform.shape == (1, lengths.item())
        return [SimpleNamespace(text="cat")]


class FixedSpeechModel(SpeechEnhancementModel):
    def __init__(self):
        self._module_names = ("generator",)
        self.generator = FixedRecognizerGenerator()


class FixtureTrainer(speech.GuidedSEMambaPPTrainer):
    def validate_checkpoint(self, training_state, progress):
        state = load_tensors(training_state)
        assert state["optimizer"] == "fixture"
        assert bool(state["epoch_order"]) == bool(progress["offset"])
        assert progress.keys() == {"step", "epoch", "offset"}

    def validate_restored_checkpoint(self, models, training_state, progress):
        assert isinstance(models["model"], FixedSpeechModel)
        self.validate_checkpoint(training_state, progress)


@pytest.fixture
def fixed_speech_model():
    return FixedSpeechModel()


@pytest.fixture
def speech_training(tmp_path, monkeypatch, fixed_speech_model):
    """Run the speech Trainer and WER on CPU with a real history and synthetic updates."""
    update = Mock()
    update.step.return_value = {}
    update.training_state.return_value = {"optimizer": "fixture"}
    monkeypatch.setattr(speech, "GANUpdate", lambda *args, **kwargs: update)

    def make(*, train_ids=("train-1",), evaluation_ids=("eval-1",), test_material=True,
             plan=("train",), **trainer_settings):
        splits = {"adapt": list(train_ids), "holdout": list(evaluation_ids)}
        wave = torch.zeros(32)
        version = SimpleNamespace(
            sample_ids=lambda split: splits[split],
            get_sample=lambda uid: Sample(uid, (wave, wave), {"transcript": "cat"}),
        )
        dataset = SimpleNamespace(open_version=lambda version_id: version)
        settings = dict(device="cpu", split="holdout", test_material=test_material)
        config = {"plan": list(plan), "components": {"validation": {
            "implementation": "methods.asr_guided_se.v1.evaluation.WordErrorRate", "settings": settings,
        }}}
        trainer = FixtureTrainer(**{
            "epochs": 1, "batch_size": 1, "micro_batch_size": 1, "window": 2048, "device": "cpu",
            "selection_metric": "wer", "train_split": "adapt", **trainer_settings,
        })
        provided = dict(model=fixed_speech_model, dataset=dataset, trainer=trainer,
                        validation=WordErrorRate(**settings))
        versions = {"dataset": "speech-fixture-v1"}
        components = Components(config, tmp_path, versions=versions)
        monkeypatch.setattr(components, "create", lambda name, expected, **kwargs: provided[name])

        def validate_model_state(name, state):
            assert name == "model"
            model = FixedSpeechModel()
            model.load_state_dict(state)
            return model

        monkeypatch.setattr(components, "validate_model_state", validate_model_state, raising=False)
        store = Store(tmp_path / "store")
        with store.transaction(write=True) as db:
            run = store.create_run(db, store.create_branch(db), config, mode="train", versions=versions)
        return RunContext(store, run), components, trainer

    return make
