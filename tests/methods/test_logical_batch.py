"""Unequal valid lengths, error masks, tail batches and per-resolution denominators."""

import random
from types import SimpleNamespace

import pytest
import torch

from methods.asr_guided_se.v1.config import GuidanceV1
from methods.asr_guided_se.v1.data import WaveBatch
from methods.asr_guided_se.v1.loss import guidance_labels
from methods.asr_guided_se.v1.trainer import GANUpdate


class Recognizer:
    samples_per_encoder_frame = 100

    def enable_tdt_loss(self):
        pass

    def recognize(self, waves, lengths):
        token = 7 if waves[0, 0].item() > 0 else 9
        return [SimpleNamespace(tokens=[SimpleNamespace(token_id=token, start_offset=1, end_offset=5)])]

    def loss_from_ids(self, waves, lengths, ids, *, deterministic_tdt):
        # Both RNG streams must agree across partitions.
        return waves.square().mean(1) * (random.random() + torch.rand((), device=waves.device))


class Generator(torch.nn.Module):
    hop = 100

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(.43))

    def recognizer(self):
        return Recognizer()

    def forward(self, clean, noisy, lengths):
        audio = noisy * self.gain
        ref, est = [wave[:, None, ::self.hop].expand(-1, 3, -1) for wave in (clean, audio)]
        return dict(audio=audio, clean_mag=ref, mag=est, clean_phase=ref, phase=est,
                    clean_complex=ref[..., None], complex=est[..., None], recomputed=est[..., None] * .62)


class Discriminator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(.52))

    def forward(self, clean, enhanced):
        real, fake = (wave[:, ::8] * self.gain for wave in (clean, enhanced))
        return [real], [fake], [real[:, ::2]], [fake[:, ::2]]


def run_updates(devices, chunks):
    def model(device):
        return SimpleNamespace(generator=Generator().to(device), cqt=Discriminator().to(device),
                               mrd=Discriminator().to(device), guidance=GuidanceV1(
                                   tdt_loss_enabled=True, error_weight_enabled=True, error_weight_alpha=3.))
    models = [model(device) for device in devices]
    update = GANUpdate(models[0], replicas=models[1:], grad_clip=.75)
    rng = torch.Generator().manual_seed(97)
    random.seed(123)
    torch.random.default_generator.manual_seed(431)
    clean, noisy = [torch.randn(3, 2048, generator=rng) for _ in range(2)]
    clean[:, 0] = torch.tensor([1., -1., 1.])
    noisy[:, 0] = 1
    spans = [(0, n, 2048, n) for n in (401, 1391, 2048)]
    for row, (_, length, _, _) in enumerate(spans):
        clean[row, length:] = noisy[row, length:] = 0
    def batches():
        i = 0
        for rank, size in chunks:
            cut = slice(i, i + size)
            yield WaveBatch(clean[cut].to(devices[rank]), noisy[cut].to(devices[rank]),
                            list(clean[cut]), spans[cut])
            i += size
        assert i == len(clean)
    metrics = []
    gradients = []
    for _ in range(2):
        metrics.append(update.step(list(batches()), accumulation=len(chunks)))
        gradients.extend(module.gain.grad.detach().cpu().clone() for module in
                         (models[0].generator, models[0].cqt, models[0].mrd))
    update.end_epoch()
    values = []
    for opt in (update.optim_g, update.optim_d):
        for parameter, state in opt.state.items():
            values.extend([parameter.detach().cpu(), *(v.cpu() for v in state.values())])
    return metrics, gradients + values, [s.state_dict() for s in (update.scheduler_g, update.scheduler_d)]


@pytest.mark.parametrize("parallel", [False, True], ids=["cpu", "two-cuda-devices"])
def test_partition_preserves_logical_gan_update(parallel):
    if parallel and torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required")
    if parallel:
        from methods.asr_guided_se.v1.random import set_determinism
        set_determinism(True, cuda=True)
    devices = ["cuda:0", "cuda:1"] if parallel else ["cpu"]
    whole = run_updates(devices[:1], [(0, 3)])
    parts = run_updates(devices, [(0, 2), (int(parallel), 1)])
    for expected, actual in zip(whole[0], parts[0], strict=True):
        assert actual == pytest.approx(expected, abs=2e-6, rel=2e-5)
    for expected, actual in zip(whole[1], parts[1], strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert whole[2] == parts[2]


def test_tdt_only_skips_enhanced_recognition_and_retains_targets():
    calls = []
    def recognize(wave, kind):
        calls.append(kind)
        return SimpleNamespace(tokens=[SimpleNamespace(token_id=3, start_offset=1, end_offset=3)])
    wave = torch.tensor([[.4] * 800], requires_grad=True)
    args = dict(full_references=[wave[0].detach()], recognize=recognize, asr=Recognizer())
    span = [(0, 621, 800, 621)]
    state = torch.get_rng_state()
    only = guidance_labels(GuidanceV1(tdt_loss_enabled=True), wave, span, **args)
    assert calls == ["clean"] and only[0] is None
    both = guidance_labels(GuidanceV1(tdt_loss_enabled=True, error_weight_enabled=True), wave, span, **args)
    assert calls == ["clean", "clean", "enhanced"] and both[0].shape == wave.shape
    assert only[2] == both[2] == [[3]]
    torch.testing.assert_close(only[1], both[1], rtol=0, atol=0)
    assert torch.equal(state, torch.get_rng_state())


def test_tdt_cpu_rejected_only_for_training(tmp_path):
    from automl.experiment.config import resolve_config
    from automl.experiment import ExperimentError
    prefix = "methods.asr_guided_se.v1"
    manifest = tmp_path / "pairs"
    manifest.write_text("{}\n")
    raw = {"plan": ["train"], "components": {
        "model": {"implementation": prefix + ".model.SpeechEnhancementModel", "settings": {
            "guidance": {"tdt_loss_enabled": True}}},
        "dataset": {"implementation": prefix + ".data.VoiceBankPairs", "settings": {"manifest": str(manifest)}},
        "trainer": {"implementation": prefix + ".trainer.GuidedSEMambaPPTrainer", "settings": {"device": "cpu"}},
        "evaluator": {"implementation": prefix + ".evaluation.WordErrorRate", "settings": {"device": "cpu"}},
    }}
    with pytest.raises(ExperimentError, match="TDT training requires a CUDA"):
        resolve_config(raw, tmp_path)
    assert resolve_config({**raw, "plan": ["evaluate"]}, tmp_path)["plan"] == ["evaluate"]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_fused_semambapp_update_across_devices():
    from methods.asr_guided_se.v1.model import SpeechEnhancementModel
    from methods.asr_guided_se.v1.random import set_determinism

    set_determinism(True, cuda=True)
    architecture = dict(hid_feature=8, num_tfmamba=1, d_state=4, d_conv=2, mrd_channels=4, cqt_channels=4,
                        scan_backend="fused")
    rng = torch.Generator().manual_seed(49)
    noisy, clean = (torch.randn(3, 4096, generator=rng) for _ in range(2))
    lengths = (1701, 3012, 4096)
    for i, size in enumerate(lengths):
        noisy[i, size:] = clean[i, size:] = 0
    def update(parallel):
        devices = ["cuda:0", "cuda:1"] if parallel else ["cuda:0"]
        models = [SpeechEnhancementModel(architecture, seed=13).to(d) for d in devices]
        gan = GANUpdate(models[0], replicas=models[1:], valid_frame_aggregation=True, grad_clip=5.)
        batches = []
        for i, indices in enumerate(([0, 1], [2]) if parallel else ([0, 1, 2],)):
            batches.append(WaveBatch(clean[indices].to(devices[i]), noisy[indices].to(devices[i]),
                                     list(clean[indices]), [(0, lengths[j], 4096, lengths[j]) for j in indices]))
        metrics = gan.step(batches)
        tensors = []
        for optimizer in (gan.optim_g, gan.optim_d):
            for param, state in optimizer.state.items():
                tensors.extend(value.detach().cpu() for value in (param, param.grad, *state.values()))
        return metrics, tensors
    expected, before = update(False)
    actual, after = update(True)
    assert actual == pytest.approx(expected, rel=2e-5, abs=2e-6)
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fused scan required")
def test_ordered_scan_matches_native_mixer_forward_and_gradients():
    from methods.asr_guided_se.v1.semambapp import SelectiveSSM, _fused_mixer, _ordered_fused_mixer

    torch.manual_seed(37)
    mixer = SelectiveSSM(8, d_state=4, d_conv=2).cuda()
    hidden = torch.randn(3, 21, 8, device="cuda", requires_grad=True)
    upstream = torch.randn_like(hidden)
    expected = _fused_mixer(mixer, hidden)
    actual = _ordered_fused_mixer(mixer, hidden)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    inputs = (hidden, *mixer.parameters())
    a = torch.autograd.grad(actual, inputs, upstream)
    b = torch.autograd.grad(expected, inputs, upstream)
    for partial, reference in zip(a, b, strict=True):
        torch.testing.assert_close(partial, reference, rtol=2e-5, atol=2e-6)
