"""Scalar CPU references for the speech method's valid-frame reductions."""

import math

import pytest
import torch

from speech_numeric_assertions import assert_finite, assert_finite_close

from methods.asr_guided_se.v1.loss import frame_denominators, frame_weight_and_valid, weighted_mean


@pytest.mark.parametrize("lengths", [(0, 63, 100, 128, 2048), (0, 0)])
def test_weighted_frame_reduction_matches_scalar_reference(lengths):
    window = 2048
    error_centers = ({0, 64}, {0, 64}, {0, 64, 100}, {64, 128}, {0, 64, 100, 128, 256, 512, 2047})[:len(lengths)]
    mask = torch.tensor([[sample in errors for sample in range(window)] for errors in error_centers])
    content = torch.tensor(lengths)
    shards = (slice(0, 1), slice(1, None))
    totals = frame_denominators([(mask[shard], content[shard], []) for shard in shards], window, 100, 3.0)
    assert totals.keys() == {64, 100, 128, 256, 512}

    for hop in (64, 100, 128, 256, 512):
        centers = list(range(0, window + 1, hop))
        weights = []
        for length, errors in zip(lengths, error_centers, strict=True):
            row = []
            for center in centers:
                if length == 0 or center > length:
                    row.append(0)
                else:
                    row.append(4 if center < length and center in errors else 1)
            weights.append(row)
        values = [[[10 * (row + 1) + band + frame for frame in range(len(centers))] for band in range(2)]
                  for row in range(len(lengths))]
        numerator = math.fsum(value * weight for row, bands in enumerate(values)
                              for band in bands for value, weight in zip(band, weights[row], strict=True))
        frame_total = sum(map(sum, weights))
        assert totals[hop] == frame_total
        denominator = frame_total * 2  # Each frame contributes two frequency bins.
        expected = numerator / denominator if denominator else 0.0

        tensor = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        actual = tensor.new_zeros(())
        actual_numerator = 0.0
        for shard in shards:
            weight, valid = frame_weight_and_valid(mask[shard], content[shard], len(centers), hop, 3.0, tensor.dtype)
            actual = actual + weighted_mean(tensor[shard], weight, valid, 2, total_weight=totals[hop])
            actual_numerator += 2 * weighted_mean(tensor[shard], weight, valid, 2, total_weight=1).item()

        assert actual_numerator == numerator
        assert_finite((actual, expected))
        assert actual.item() == pytest.approx(expected, abs=1e-12)
        actual.backward()
        expected_gradient = torch.tensor(
            [[[weight / denominator if denominator else 0.0 for weight in row]] * 2 for row in weights],
            dtype=tensor.dtype,
        )
        assert_finite_close(tensor.grad, expected_gradient, rtol=0, atol=1e-15)
