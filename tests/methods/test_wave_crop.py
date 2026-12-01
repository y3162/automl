"""CPU checks for the method's fixed-length training window."""

import pytest
import torch

from automl.dataset import Sample
from methods.asr_guided_se.v1.data import WaveCrop


def test_wave_crop_replays_recorded_spans_and_padding():
    samples = [
        Sample("long", (torch.tensor([1., 2., 3., 4.]), torch.tensor([5., 6., 7., 8.]))),
        Sample("short", (torch.tensor([9.]), torch.tensor([10.]))),
    ]
    transform = WaveCrop(window=3, seed=42)
    output = transform.apply((samples, 1))
    assert output.reproduction == [
        {"start": 1, "length": 3, "window": 3, "source_length": 4},
        {"start": 0, "length": 1, "window": 3, "source_length": 1},
    ]
    assert transform.apply((samples, 0)).reproduction[0]["start"] == 0
    other_epoch = transform.apply((samples, 0), reproduction=output.reproduction)
    for result in (output, other_epoch):
        assert result.data.clean.tolist() == [[2., 3., 4.], [9., 0., 0.]]
        assert result.data.noisy.tolist() == [[6., 7., 8.], [10., 0., 0.]]
        assert [ref.tolist() for ref in result.data.references] == [[1., 2., 3., 4.], [9.]]
        assert result.data.lengths.tolist() == [3, 1]
    with pytest.raises(ValueError, match="start is invalid"):
        transform.apply((samples, 1), reproduction=[{**output.reproduction[0], "start": 2}, output.reproduction[1]])
