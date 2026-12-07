"""Finite operands are required for a speech numerical comparison."""

import math
from collections.abc import Mapping

import torch


def assert_finite(value, name="value"):
    if isinstance(value, Mapping):
        for key, part in value.items():
            assert_finite(part, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, part in enumerate(value):
            assert_finite(part, f"{name}[{index}]")
    elif isinstance(value, torch.Tensor):
        assert torch.isfinite(value).all(), f"{name} must be finite"
    else:
        assert math.isfinite(value), f"{name} must be finite"


def assert_finite_close(actual, expected, **tolerances):
    assert_finite(actual, "actual")
    assert_finite(expected, "expected")
    torch.testing.assert_close(actual, expected, **tolerances)
