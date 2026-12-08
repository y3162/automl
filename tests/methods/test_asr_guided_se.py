"""Regression values from the audio-db CPU reference GAN update."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nnAudio")
pytest.importorskip("torchaudio")

from speech_numeric_assertions import assert_finite, assert_finite_close

from automl.experiment import load_start_config
from automl.experiment.config import load_implementation
from methods.asr_guided_se.v1 import semambapp
from methods.asr_guided_se.v1.data import WaveBatch
from methods.asr_guided_se.v1.error_mask import centered_token_ids, crop_error_mask
from methods.asr_guided_se.v1.loss import frame_weight_and_valid, weighted_mean
from methods.asr_guided_se.v1.model import SpeechEnhancementModel, load_tensors, save_tensors
from methods.asr_guided_se.v1.parakeet import checkpoint_features, checkpoint_subsampling
from methods.asr_guided_se.v1.trainer import GANUpdate, GuidedSEMambaPPTrainer


class FrozenFixture(torch.nn.Module):
    samples_per_encoder_frame = 1280
    encoder_dim = 8
    encoder_layers = 16

    def __init__(self):
        super().__init__()
        self.source = torch.nn.Parameter(torch.ones(8))
        self.seen = []

    def encode_layer(self, waveforms, lengths, layer):
        self.seen.append((layer, torch.is_grad_enabled()))
        hidden = (self.source.view(1, -1, 1) + float(layer)).expand(len(waveforms), 8, 2).contiguous()
        return hidden, torch.full_like(lengths, 2)

    def recognize(self, waveforms, lengths):
        return [SimpleNamespace(tokens=[SimpleNamespace(token_id=7, start_offset=0, end_offset=2)])]

    def enable_tdt_loss(self):
        pass

    def loss_from_ids(self, waveforms, lengths, token_ids, *, deterministic_tdt):
        assert token_ids == [[7]]
        return waveforms.square().mean()


def test_training_config_selects_the_versioned_backbone():
    root = Path(__file__).resolve().parents[2]
    config = load_start_config(root / "configs/asr_guided_se/v1/train.yaml")
    model = next(item for item in config["components"] if item["name"] == "model")
    component = load_implementation(model["class_name"])
    assert component is SpeechEnhancementModel
    settings = component.resolve_settings(model["settings"], root)
    assert settings["backbone"] == "semambapp"
    assert component.resolve_settings({}, root)["backbone"] == settings["backbone"]
    with pytest.raises(ValueError, match="Unknown speech backbone"):
        component.resolve_settings({"backbone": "unknown"}, root)


@pytest.mark.parametrize("value", [-1, False, True, 0.0, 1.5, "2"])
def test_invalid_num_tfmamba_rejected_before_acceptance_and_at_construction(value, tmp_path):
    architecture = {"num_tfmamba": value}
    with pytest.raises(ValueError, match="num_tfmamba"):
        SpeechEnhancementModel.resolve_settings({"architecture": architecture}, tmp_path)
    with pytest.raises(ValueError, match="num_tfmamba"):
        SpeechEnhancementModel(architecture)
    with pytest.raises(ValueError, match="num_tfmamba"):
        semambapp.SEMambaPP(architecture)


@pytest.mark.parametrize("value", [3.0, 3.9, True, "3"])
@pytest.mark.parametrize("field", ["hid_feature", "d_state", "d_conv", "expand", "mrd_channels", "cqt_channels",
                                   "mrd_resolutions", "cqt_hops", "cqt_octaves", "cqt_bins_per_octave"])
def test_discrete_architecture_fields_reject_coercion(field, value, tmp_path):
    if field == "mrd_resolutions":
        value = [[512, value, 240]]
    elif field in {"cqt_hops", "cqt_octaves", "cqt_bins_per_octave"}:
        value = [value] * 3
    with pytest.raises(ValueError, match=field):
        SpeechEnhancementModel.resolve_settings({"architecture": {field: value}}, tmp_path)


def test_resolved_discriminator_architecture_matches_built_modules(tmp_path):
    architecture = {"hid_feature": 4, "num_tfmamba": 0, "mrd_resolutions": [[512, 50, 240]], "mrd_channels": 3,
                    "cqt_hops": [128], "cqt_octaves": [2], "cqt_bins_per_octave": [12], "cqt_channels": 4}
    settings = SpeechEnhancementModel.resolve_settings({"architecture": architecture}, tmp_path)
    recorded = json.loads(json.dumps(settings))
    assert {field: recorded["architecture"][field] for field in architecture} == architecture
    model = SpeechEnhancementModel(**recorded)
    mrd, = model.mrd.discriminator.discriminators
    cqt, = model.cqt.discriminator.discriminators
    assert mrd.resolution == (512, 50, 240)
    assert mrd.convs[0].out_channels == 3
    assert (cqt.hop_length, cqt.n_octaves, cqt.bins_per_octave, cqt.convs[0].out_channels) == (128, 2, 12, 4)


@pytest.mark.parametrize(("overrides", "expected"), [({}, 4), ({"num_tfmamba": 0}, 0), ({"num_tfmamba": 2}, 2)])
def test_num_tfmamba_matches_network_structure(overrides, expected, tmp_path):
    settings = SpeechEnhancementModel.resolve_settings(
        {"architecture": {"hid_feature": 8, "d_state": 2, **overrides}}, tmp_path)
    architecture = semambapp.Architecture(**settings["architecture"])
    network = semambapp.SEMambaPP(architecture.network())
    assert len(network.TSMamba) == architecture.num_tfmamba == expected
    assert network.dense_encoder.dense_conv_1[0].weight.numel() > 0
    assert network.mask_decoder.mask_conv[0].weight.numel() > 0
    assert network.phase_decoder.phase_conv[0].weight.numel() > 0


def test_reference_gan_update_with_accumulation():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        asr = FrozenFixture()
        architecture = dict(hid_feature=8, num_tfmamba=1, d_state=4, d_conv=2)
        guidance = dict(asr_features_enabled=True, encoder_layer=3, tdt_loss_enabled=True, error_weight_enabled=True)
        model = SpeechEnhancementModel(architecture, guidance, seed=1234, backbone="semambapp", asr=asr)
        assert isinstance(model.generator, semambapp.GuidedSEMambaPPGenerator)
        update = GANUpdate(model)
        rng = torch.Generator().manual_seed(3)
        noisy, clean = (torch.randn(1, 2048, generator=rng) for _ in range(2))
        batch = WaveBatch(clean, noisy, [clean[0]], [(0, 2048, 2048, 2048)])
        metrics = update.step([batch, batch], accumulation=2)
        assert asr.seen == [(3, False)] * 4
        assert not asr.training and asr.source.grad is None
        expected = dict(generator=36.0371628, discriminator=5.8139176, tdt=0.00566724,
                        adversarial=5.6360559, matching=26.891161, mel=4.7970333,
                        magnitude=0.9903367, phase=4.9529495, complex=5.2288241, consistency=1.2450476)
        assert_finite((metrics, expected))
        assert metrics == pytest.approx(expected, rel=2e-5, abs=1e-7)
        state = load_tensors(model.state_dict())
        assert set(state) == {"generator", "mrd", "cqt"}
        assert set(state["generator"]) == set(model.generator.state_dict())
        assert state["generator"]["generator.encoder_layer_index"].item() == 3
        bias = state["generator"]["generator.asr_fuse.bias"][:4].tolist()
        expected_bias = [0.08472943, 0.05746167, -0.07238643, 0.04355210]
        assert_finite((bias, expected_bias))
        assert bias == pytest.approx(expected_bias, abs=2e-7)
        restored = SpeechEnhancementModel(architecture, guidance, seed=0, asr=FrozenFixture())
        restored.load_state_dict(state)
        with torch.no_grad():
            assert_finite_close(restored.generator(clean, noisy)["audio"], model.generator(clean, noisy)["audio"],
                                rtol=0, atol=0)
        update.end_epoch()
        device = torch.device("cpu")
        trainer = GuidedSEMambaPPTrainer(device="cpu")
        training_state = load_tensors(trainer._training_state(update, None, 0))
        expected = update.step([batch])
        resumed = GANUpdate(restored)
        resumed.restore_training(training_state, device)
        assert resumed.step([batch]) == expected
        for name in state:
            assert_finite_close(getattr(restored, name).state_dict(), getattr(model, name).state_dict(), rtol=0, atol=0)

        models = {"model": restored}
        progress = {"step": 1, "epoch": 1, "offset": 0}
        python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        trainer.validate_restored_checkpoint(models, save_tensors(training_state), progress)
        assert random.getstate() == python_rng
        observed_numpy = np.random.get_state()
        assert (observed_numpy[0], observed_numpy[2:]) == (numpy_rng[0], numpy_rng[2:])
        np.testing.assert_array_equal(observed_numpy[1], numpy_rng[1])
        torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)

        group = training_state["optim_g"]["param_groups"][0]
        index = group["params"][1]
        group["params"][1] = group["params"][0]
        with pytest.raises(ValueError, match="optim_g parameters do not match"):
            trainer.validate_restored_checkpoint(models, save_tensors(training_state), progress)
        group["params"][1] = index

        moments = next(iter(training_state["optim_g"]["state"].values()))
        optimizer_step = moments["step"]
        moments["step"] = optimizer_step.new_tensor(1.5)
        with pytest.raises(ValueError, match="optim_g step must be a finite nonnegative integer"):
            trainer.validate_restored_checkpoint(models, save_tensors(training_state), progress)
        moments["step"] = optimizer_step
        moments["exp_avg"] = torch.zeros(moments["exp_avg"].numel() + 1)
        with pytest.raises(ValueError, match="optim_g exp_avg shape"):
            trainer.validate_restored_checkpoint(models, save_tensors(training_state), progress)

        state["generator"]["generator.asr_fuse.bias"][0] = torch.nan
        with pytest.raises(ValueError, match="Non-finite checkpoint tensor generator"):
            restored.load_state_dict(state)
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def adamw_checkpoint_validation():
    model = SimpleNamespace(generator=torch.nn.Linear(2, 2), mrd=torch.nn.Linear(2, 2), cqt=torch.nn.Linear(2, 2))
    update = GANUpdate(model, prepare_recognizers=False)
    for optimizer in (update.optim_g, update.optim_d):
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    state = {**update.training_state(torch.device("cpu")), "epoch_order": None}
    trainer = GuidedSEMambaPPTrainer(device="cpu", resume_optimizer_matching="allow_legacy_position")

    def validate():
        trainer.validate_restored_checkpoint(
            {"model": model}, save_tensors(state), {"step": 1, "epoch": 0, "offset": 0},
        )

    return state, validate


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("param_names", "weight", "saved parameter names"),
    ("param_names", ["weight", "weight"], "saved parameter names"),
    ("param_names", ["weight", "different_bias"], "saved parameter names"),
    ("params", [False, 1], "state IDs must be unique nonnegative integers"),
    ("eps", -3., "eps must be finite and nonnegative"),
    ("weight_decay", -.01, "weight_decay must be finite and nonnegative"),
    ("betas", (.8, 1.), "betas must be finite"),
    ("maximize", "false", "maximize must be a boolean"),
    ("foreach", 1, "foreach must be a boolean or null"),
    ("amsgrad", True, "max_exp_avg_sq shape"),
])
def test_optimizer_rejects_invalid_named_group_with_legacy_permission(adamw_checkpoint_validation, field, value, reason):
    state, validate = adamw_checkpoint_validation
    state["optim_g"]["param_groups"][0][field] = value
    with pytest.raises(ValueError, match=reason):
        validate()


def test_optimizer_validates_positional_slots_before_pytorch_casts_them(adamw_checkpoint_validation):
    state, validate = adamw_checkpoint_validation
    saved = state["optim_g"]
    group = saved["param_groups"][0]
    del group["param_names"]
    index = group["params"][0]
    moments = saved["state"].pop(index)
    saved["state"][float(index)] = moments
    with pytest.raises(ValueError, match="unknown parameter ID"):
        validate()
    saved["state"].pop(float(index))
    saved["state"][index] = moments

    moments["step"] = True
    with pytest.raises(ValueError, match="step must be a finite nonnegative integer"):
        validate()
    moments["step"] = 1  # Old AdamW saved this counter as a Python integer.
    validate()

    moments["exp_avg_sq"] = moments["exp_avg_sq"].double().fill_(-1e-300)
    with pytest.raises(ValueError, match="exp_avg_sq must be nonnegative"):
        validate()


@pytest.mark.parametrize("name", ["optim_g", "optim_d"])
def test_speech_continuation_requires_optimizer_history_after_an_update(adamw_checkpoint_validation, name):
    state, validate = adamw_checkpoint_validation
    slots = state[name]["state"]
    slots.pop(next(iter(slots)))
    validate()  # A parameter that never received a gradient need not have a slot.
    slots.clear()
    with pytest.raises(ValueError, match=f"{name} has no saved AdamW history"):
        validate()


@pytest.mark.parametrize("damage", ["word", "position", "gaussian_flag"])
def test_optimizer_validation_rejects_coerced_numpy_rng(adamw_checkpoint_validation, damage):
    state, validate = adamw_checkpoint_validation
    algorithm, words, position, has_gauss, cached_gauss = state["numpy"]
    if damage == "word":
        words[1] = 48.75
    elif damage == "position":
        position = 1.5
    else:
        has_gauss = 2
    state["numpy"] = (algorithm, words, position, has_gauss, cached_gauss)
    with pytest.raises(ValueError, match="Invalid NumPy MT19937 state"):
        validate()


def test_errors_are_local_to_clean_token_times_and_content():
    clean = [dict(token_id=7, start_offset=0, end_offset=2), dict(token_id=9, start_offset=2, end_offset=4)]
    hypothesis = [dict(token_id=7, start_offset=0, end_offset=1)]
    mask = crop_error_mask(clean, hypothesis, crop_start=10, content_length=25, window=40, hop=10, full_length=44)
    assert mask == [False] * 10 + [True] * 15 + [False] * 15
    assert centered_token_ids(clean, 10, 20, 10) == [7]
    weights, valid = frame_weight_and_valid(torch.tensor([mask]), torch.tensor([25]), 5, 10, 1, torch.float32)
    values = torch.arange(5., requires_grad=True)
    result = weighted_mean(values[None, :], weights, valid, 1)
    result.backward()
    assert_finite_close(values.grad, torch.tensor([.2, .4, .4, 0., 0.]))


def test_parakeet_v2_convolves_the_entire_padded_batch():
    subsampling = pytest.importorskip("nemo.collections.asr.parts.submodules.subsampling")
    module = subsampling.ConvSubsampling("dw_striding", 8, feat_in=16, feat_out=8, conv_channels=2)
    features = torch.randn(2, 16, 33)
    features[1, :, 17:] = 0
    features.requires_grad_()
    embeddings, lengths = checkpoint_subsampling(SimpleNamespace(pre_encode=module), features, torch.tensor([33, 17]))
    # NeMo 2 used a plain Sequential here, including convolution biases in padded frames.
    convolved = torch.nn.Sequential.forward(module.conv, features.transpose(1, 2).unsqueeze(1))
    expected = module.out(convolved.transpose(1, 2).flatten(2))
    assert lengths.tolist() == [5, 3]
    assert_finite_close(embeddings, expected, atol=0, rtol=0)
    actual_grad, = torch.autograd.grad(embeddings.sum(), features)
    expected_grad, = torch.autograd.grad(expected.sum(), features)
    assert_finite_close(actual_grad, expected_grad, atol=0, rtol=0)


def test_parakeet_v2_filterbank_and_waveform_gradient():
    features = pytest.importorskip("nemo.collections.asr.parts.preprocessing.features")
    featurizer = features.FilterbankFeatures(n_fft=512, n_window_size=320, n_window_stride=160, nfilt=4,
                                             pad_to=0, dither=0., use_grads=True).eval()
    wave = ((torch.arange(1024) * 31) % 167 - 83).float() / 83
    batch = torch.stack((wave, torch.nn.functional.pad(wave[:521], (0, 503)))).requires_grad_()
    mel, lengths = checkpoint_features(featurizer, batch, torch.tensor([1024, 521]))
    assert lengths.tolist() == [7, 4]
    assert torch.count_nonzero(mel[1, :, 4:]) == 0
    actual = mel[1, :, 3].tolist()
    expected = [-0.873455, -1.4119275, -1.4897461, -1.4779474]
    assert_finite((actual, expected))
    assert actual == pytest.approx(expected, abs=2e-6)
    (mel * torch.linspace(-0.5, 0.5, mel.numel()).reshape_as(mel)).sum().backward()
    actual = batch.grad[1, 519:523].tolist()
    expected = [0.00016557425, 0.0061284853, 0.0057882136, 0.0045900596]
    assert_finite((actual, expected))
    assert actual == pytest.approx(expected, abs=3e-7)


@pytest.mark.parametrize("waveform", [torch.tensor([0.25]), torch.linspace(-0.25, 0.25, 160), torch.zeros(160)])
def test_parakeet_filterbank_zero_pads_short_waveforms(waveform):
    features = pytest.importorskip("nemo.collections.asr.parts.preprocessing.features")
    featurizer = features.FilterbankFeatures(n_fft=512, n_window_size=320, n_window_stride=160, nfilt=4,
                                             pad_to=0, dither=0.).eval()
    original = waveform.unsqueeze(0)
    padded = torch.zeros(1, 257)
    padded[:, :waveform.numel()] = original
    actual, lengths = checkpoint_features(featurizer, original, torch.tensor([waveform.numel()]))
    expected, expected_lengths = checkpoint_features(featurizer, padded, torch.tensor([257]))
    assert lengths.tolist() == expected_lengths.tolist() == [2]
    assert_finite_close(actual, expected, rtol=0, atol=0)
