"""Unequal valid lengths, error masks, tail batches and per-resolution denominators."""

import math
import random
from types import SimpleNamespace

import pytest
import torch

from speech_numeric_assertions import assert_finite, assert_finite_close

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


def _require_cuda_devices(count):
    if not torch.cuda.is_available() or torch.cuda.device_count() < count:
        pytest.fail(f"GPU test environment requires at least {count} CUDA device(s)", pytrace=False)


@pytest.mark.parametrize("parallel", [
    pytest.param(False, id="cpu"),
    pytest.param(True, marks=pytest.mark.gpu, id="two-cuda-devices"),
])
def test_partition_preserves_logical_gan_update(parallel):
    if parallel:
        _require_cuda_devices(2)
        from methods.asr_guided_se.v1.random import set_determinism
        set_determinism(True, cuda=True)
    devices = ["cuda:0", "cuda:1"] if parallel else ["cpu"]
    whole = run_updates(devices[:1], [(0, 3)])
    parts = run_updates(devices, [(0, 2), (int(parallel), 1)])
    for expected, actual in zip(whole[0], parts[0], strict=True):
        assert_finite(expected, "expected metrics")
        assert_finite(actual, "actual metrics")
        assert actual == pytest.approx(expected, abs=2e-6, rel=2e-5)
    for expected, actual in zip(whole[1], parts[1], strict=True):
        assert_finite_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert whole[2] == parts[2]


@pytest.mark.parametrize(("actual", "expected"), [(math.inf, math.inf), (math.inf, 0.0), (0.0, math.inf), (math.nan, 0.0)])
def test_nonfinite_values_fail_the_numerical_comparison(actual, expected):
    with pytest.raises(AssertionError, match="finite"):
        assert_finite_close(torch.tensor([actual]), torch.tensor([expected]), atol=2e-6, rtol=2e-5)
    with pytest.raises(AssertionError, match="finite"):
        assert_finite(({"loss": actual}, {"loss": expected}))


def test_logical_gan_update_matches_scalar_magnitude():
    rng = torch.Generator().manual_seed(97)
    clean, noisy = [torch.randn(3, 2048, generator=rng) for _ in range(2)]
    clean[:, 0] = torch.tensor([1., -1., 1.])
    noisy[:, 0] = 1
    terms = []
    weights = []
    for row, length in enumerate((401, 1391, 2048)):
        for center in range(0, length + 1, 100):
            # The middle utterance's clean and noisy tokens differ on four frames.
            weight = 4 if row == 1 and 100 <= center < 500 else 1
            terms.append(weight * (float(clean[row, center]) - .43 * float(noisy[row, center])) ** 2)
            weights.append(weight)
    assert sum(weights) == 52
    expected = math.fsum(terms) / 52
    metrics = run_updates(["cpu"], [(0, 2), (0, 1)])[0]
    assert_finite((metrics[0]["magnitude"], expected))
    assert metrics[0]["magnitude"] == pytest.approx(expected, rel=2e-5, abs=2e-6)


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
    assert_finite_close(only[1], both[1], rtol=0, atol=0)
    assert torch.equal(state, torch.get_rng_state())


def test_tdt_cpu_rejected_only_for_training(tmp_path):
    from automl.experiment.config import resolve_config
    from automl.experiment import ExperimentError
    from methods.asr_guided_se.v1.trainer import GuidedSEMambaPPTrainer
    prefix = "methods.asr_guided_se.v1"
    manifest = tmp_path / "pairs"
    manifest.write_text("{}\n")
    raw = {"plan": ["train"], "components": {
        "model": {"implementation": prefix + ".model.SpeechEnhancementModel", "settings": {
            "guidance": {"tdt_loss_enabled": True}}},
        "dataset": {"implementation": prefix + ".data.VoiceBankPairs", "settings": {"manifest": manifest.name}},
        "trainer": {"implementation": prefix + ".trainer.GuidedSEMambaPPTrainer", "settings": {"device": "cpu"}},
        "evaluator": {"implementation": prefix + ".evaluation.WordErrorRate", "settings": {"device": "cpu"}},
    }}
    with pytest.raises(ExperimentError, match="TDT training requires a CUDA"):
        resolve_config(raw, tmp_path)
    assert resolve_config({**raw, "plan": ["evaluate"]}, tmp_path)["plan"] == ["evaluate"]
    trainer = GuidedSEMambaPPTrainer({"device": "cpu"})
    model = SimpleNamespace(guidance=GuidanceV1(tdt_loss_enabled=True))
    with pytest.raises(ValueError, match="TDT training requires a CUDA"):
        trainer.run({"model": model})


@pytest.mark.gpu
def test_fused_semambapp_update_across_devices():
    _require_cuda_devices(2)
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
    assert_finite((actual, expected))
    assert actual == pytest.approx(expected, rel=2e-5, abs=2e-6)
    for a, b in zip(before, after, strict=True):
        assert_finite_close(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.gpu
def test_ordered_scan_matches_native_mixer_forward_and_gradients():
    _require_cuda_devices(1)
    from methods.asr_guided_se.v1.semambapp import SelectiveSSM, _fused_mixer, _ordered_fused_mixer

    torch.manual_seed(37)
    mixer = SelectiveSSM(8, d_state=4, d_conv=2).cuda()
    hidden = torch.randn(3, 21, 8, device="cuda", requires_grad=True)
    upstream = torch.randn_like(hidden)
    expected = _fused_mixer(mixer, hidden)
    actual = _ordered_fused_mixer(mixer, hidden)
    assert_finite_close(actual, expected, rtol=2e-5, atol=2e-6)
    inputs = (hidden, *mixer.parameters())
    a = torch.autograd.grad(actual, inputs, upstream)
    b = torch.autograd.grad(expected, inputs, upstream)
    for partial, reference in zip(a, b, strict=True):
        assert_finite_close(partial, reference, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("during_validation", [False, True], ids=["between-updates", "in-validation"])
def test_speech_safe_stop_retains_usage_when_stop_save_fails(speech_training, monkeypatch, during_validation):
    from unittest.mock import patch

    from automl.evaluator import Evaluator
    from automl.experiment import artifacts, engine
    from automl.experiment.worker import _train

    ids = ("one", "two", "three", "four")
    context, components, _ = speech_training(train_ids=ids, save_every=None if during_validation else 2)
    store, run = context.store, context.run_id
    with store.transaction(write=True) as db:
        store.update_run(db, run, status="running")
    original_save = context.save_checkpoint

    def fail_optional_save(**options):
        if context.stop_requested():
            with patch.object(artifacts, "_copy_content", side_effect=OSError("full checkpoint disk")):
                return original_save(**options)
        return original_save(**options)

    monkeypatch.setattr(context, "save_checkpoint", fail_optional_save)
    if during_validation:
        evaluator = components.create("validation", Evaluator)
        original_measure = evaluator.evaluate

        def stop_in_measure(*args, **kwargs):
            engine.stop(store, run)
            return original_measure(*args, **kwargs)

        monkeypatch.setattr(evaluator, "evaluate", stop_in_measure)
    else:
        add = context.add

        def stop_after_third_update(**record):
            add(**record)
            if record["position"] == 3:
                engine.stop(store, run)

        monkeypatch.setattr(context, "add", stop_after_third_update)
    assert _train(context, components) is None
    (store.root / "runs" / run / "worker.exit").write_text("0")
    status = engine.status(store, run, reconcile=True)
    assert status["status"] == status["stages"]["train"] == "interrupted", status
    history = store.history(run)
    assert [u["committed"] for u in history["usage"]["records"]] == (
        [False] * 4 if during_validation else [True, True, False])
    failure, = [e["payload"] for e in history["events"] if e["kind"] == "checkpoint_failed"]
    assert failure["reason"] == "full checkpoint disk"
    assert failure["progress"]["step"] == (4 if during_validation else 3)
    points = [a for a in history["artifacts"] if a["kind"] == "checkpoint"]
    assert all(a["id"] != failure["checkpoint_id"] for a in points)
    if during_validation:
        assert not points and "No usable checkpoint" in status["resume_reason"]
        closed = context.history.list_evaluations(run, limit=5)["evaluations"]
        assert [e["state"] for e in closed] == ["interrupted"]
    else:
        point, = points
        from automl.experiment.state import decode_states

        assert status["resume_availability"] == {"state": "candidate_unverified", "checkpoint_id": point["id"]}
        with store.transaction() as db:
            states = decode_states(store.artifacts.read(db, point["id"], "states"))
        assert states["progress"] == {"step": 2, "epoch": 0, "offset": 2}
        components.validate_model_state("model", states["models"]["model"])


def test_speech_stop_surfaces_missing_training_usage(speech_training, monkeypatch):
    from automl.experiment import engine
    from automl.experiment.worker import _train

    context, components, _ = speech_training(train_ids=("one", "two"))
    with context.store.transaction(write=True) as db:
        context.store.update_run(db, context.run_id, status="running")
    # The optimizer returns but the first batch has no matching usage record.
    monkeypatch.setattr(context, "add", lambda **record: engine.stop(context.store, context.run_id))
    assert _train(context, components) is None
    history = context.store.history(context.run_id)
    assert history["runs"][0]["stages"]["train"] == "failed"
    assert any(e["kind"] == "training_usage_incomplete" for e in history["events"])
    assert not any(e["kind"] == "interruption_checkpoint_failed" for e in history["events"])


@pytest.mark.parametrize("fail_terminal", [False, True])
def test_speech_save_failure_keeps_previous_checkpoint(speech_training, monkeypatch, fail_terminal):
    from unittest.mock import patch

    from automl.experiment import artifacts
    from automl.experiment.worker import _train

    context, components, _ = speech_training(train_ids=("first", "second", "third"), save_every=1)
    save = context.save_checkpoint

    def save_with_failure(**options):
        if options["progress"]["step"] in ({2, 3} if fail_terminal else {2}):
            with patch.object(artifacts, "_copy_content", side_effect=OSError("full checkpoint disk")):
                return save(**options)
        return save(**options)

    monkeypatch.setattr(context, "save_checkpoint", save_with_failure)
    result = _train(context, components)
    history = context.store.history(context.run_id)
    failures = [event["payload"] for event in history["events"] if event["kind"] == "checkpoint_failed"]
    retained = [item for item in history["artifacts"] if item["kind"] == "checkpoint"]
    assert [event["progress"]["step"] for event in failures] == ([2, 3] if fail_terminal else [2])
    assert [item["details"]["progress"]["step"] for item in retained] == ([1] if fail_terminal else [1, 3])
    assert all(item["checkpoint_state"] == "retained" for item in retained)
    assert [record["committed"] for record in history["usage"]["records"]] == (
        [True, False, False] if fail_terminal else [True, True, True])
    state = history["runs"][0]["stages"]["train"]
    if fail_terminal:
        assert result is None and state == "failed"
    else:
        assert state == "succeeded" and result["required_checkpoint"] == retained[-1]["id"]


def test_speech_stop_reports_failure_to_capture_optional_state(speech_training, monkeypatch):
    from automl.experiment import engine
    from automl.experiment.worker import _train
    from automl.model import Model

    context, components, _ = speech_training()
    store, run = context.store, context.run_id
    with store.transaction(write=True) as db:
        store.update_run(db, run, status="running")
    start = context.start_training
    model = components.create("model", Model)

    def cannot_capture():
        raise OSError("cannot serialize stop state")

    def stop_after_start(*args, **kwargs):
        start(*args, **kwargs)
        monkeypatch.setattr(model, "state_dict", cannot_capture)
        engine.stop(store, run)

    monkeypatch.setattr(context, "start_training", stop_after_start)
    assert _train(context, components) is None
    history = store.history(run)
    assert history["runs"][0]["stages"]["train"] == "interrupted"
    diagnostic, = [e["payload"] for e in history["events"] if e["kind"] == "interruption_checkpoint_failed"]
    assert diagnostic["step"] == 0 and diagnostic["reason"] == "cannot serialize stop state"
    assert history["usage"]["commits"] == []
