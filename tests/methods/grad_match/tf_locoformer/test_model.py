"""CPU regressions for the DNS waveform model and its portable checkpoint."""

import pytest

torch = pytest.importorskip("torch")

from methods.grad_match.tf_locoformer.v1.model import TFLocoformerModel


TINY = dict(
    n_fft=64,
    hop_length=32,
    n_layers=1,
    emb_dim=16,
    attention_dim=16,
    n_heads=2,
    ffn_hidden_dim=[16, 16],
)


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _inputs():
    indices = torch.arange(2 * 257).reshape(2, 257)
    waveform = ((indices * 7 % 31) - 15) / 16 + ((indices * 3 % 29) - 14) / 32
    weights = (indices % 17 + 1) / 8
    return waveform, weights


def _assert_reference(actual, expected):
    expected = torch.tensor(expected, dtype=torch.float32)
    assert torch.isfinite(expected).all()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-7)


def test_dns_defaults_match_reference():
    network = TFLocoformerModel({}).network
    assert (network.n_fft, network.hop_length, network.normalize_variance) == (256, 128, True)
    assert len(network.separator.blocks) == 6
    assert sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad) == 14_973_314


@pytest.mark.parametrize("checkpoint_blocks", [False, True])
def test_forward_and_backward_match_reference(checkpoint_blocks):
    # Captured on CPU from audio-db 8ed1ba3 with torch 2.6.0 and checked
    # against TF-Locoformer's standalone separator at 7a61546 with the same
    # ESPnet Xavier initialization and centered Hann waveform frontend.
    model = TFLocoformerModel({
        "seed": 11,
        "architecture": TINY,
        "checkpoint_blocks": checkpoint_blocks,
    })
    waveform, weights = _inputs()
    waveform.requires_grad_()
    output = model(waveform)
    assert output.shape == waveform.shape

    separator = model.network.separator
    convolution = separator.conv[0].weight
    attention = separator.blocks[0].frame_path.attn.qkv.weight
    conv_indices = [0, 53, 139, 255]
    attention_indices = [0, 107, 461, 666]
    _assert_reference(convolution.flatten()[conv_indices], [-0.128167108, -0.012251997, -0.028103156, 0.036248289])
    _assert_reference(attention.flatten()[attention_indices], [0.111676872, -0.181616992, -0.199769154, 0.122366697])

    samples = [0, 13, 32, 65, 128, 209, 256]
    _assert_reference(output[:, samples], [
        [-0.324270874, 0.050194990, -0.045094416, 0.658058167, -0.258447230, -0.330808997, 0.141434267],
        [-0.173255384, -0.314565003, -0.231663808, 0.417163968, -0.294693798, 0.471411645, 0.023876151],
    ])

    loss = output.square().mul(weights).mean()
    _assert_reference(loss, 0.101348750)
    loss.backward()
    _assert_reference(waveform.grad[:, samples], [
        [-0.0001415953, -0.0003246288, 0.0001333667, -0.0009426373, -0.0013456629, 0.0029063560, 0.0015093153],
        [-0.0010807691, 0.0018183041, -0.0003306962, -0.0005384236, 0.0010811270, 0.0010233579, 0.0006329163],
    ])
    _assert_reference(convolution.grad.flatten()[conv_indices], [
        -0.0219885800, -0.0138284275, -0.0107183885, 0.0065536364,
    ])
    _assert_reference(attention.grad.flatten()[attention_indices], [
        0.0003010184, -0.0005331624, 0.0009419866, -0.0001654305,
    ])
    for name, parameter in model.network.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name


def test_checkpoint_round_trip_and_seed_isolation():
    waveform, _ = _inputs()
    rng_state = torch.get_rng_state()
    model = TFLocoformerModel({"seed": 11, "architecture": TINY})
    assert torch.equal(torch.get_rng_state(), rng_state)

    model(waveform).square().mean().backward()
    optimizer = torch.optim.AdamW(model.network.parameters())
    optimizer.step()
    state = model.state_dict()
    assert isinstance(state, bytes)

    restored = TFLocoformerModel({"seed": 12, "architecture": TINY})
    restored.load_state_dict(state)
    with torch.no_grad():
        torch.testing.assert_close(restored(waveform), model(waveform), rtol=0, atol=0)


def test_block_checkpointing_preserves_dropout_gradients():
    architecture = {**TINY, "dropout": 0.2}
    waveform, _ = _inputs()
    outputs = []
    gradients = []
    rng_states = []
    for checkpoint_blocks in (False, True):
        model = TFLocoformerModel({"architecture": architecture, "checkpoint_blocks": checkpoint_blocks})
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(29)
            output = model(waveform)
            output.square().mean().backward()
            rng_states.append(torch.get_rng_state())
        outputs.append(output.detach())
        gradients.append({
            name: parameter.grad for name, parameter in model.network.named_parameters() if parameter.requires_grad
        })
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    assert torch.equal(rng_states[0], rng_states[1])


def test_short_waveform_is_rejected():
    model = TFLocoformerModel({"architecture": TINY})
    with pytest.raises(ValueError, match="short"):
        model(torch.ones(1, 32))


def test_positive_variance_normalization_at_tiny_amplitude():
    model = TFLocoformerModel({"architecture": TINY})
    waveform, _ = _inputs()
    amplitude = 2.0**-24
    scale = (waveform * amplitude).std(dim=-1)
    assert ((scale > 0) & (scale < 1e-6)).all()
    with torch.no_grad():
        expected = model(waveform) * amplitude
        actual = model(waveform * amplitude)
    assert torch.isfinite(expected).all()
    assert (expected != 0).any()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("value", [0.0, 1.0, float("nan"), float("inf")])
def test_zero_or_nonfinite_variance_propagates_to_the_estimate(value):
    model = TFLocoformerModel({"architecture": TINY})
    with torch.no_grad():
        estimate = model(torch.full((1, 257), value))
    assert torch.isnan(estimate).all()
