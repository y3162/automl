import math

import pytest

torch = pytest.importorskip("torch")

from automl.experiment.state import json_bytes
from methods.grad_match.tf_locoformer.v1 import evaluate
from methods.grad_match.tf_locoformer.v1.data import Chunk, _redistribute


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_reporter_groups_follow_logical_ranks(world_size, monkeypatch):
    loss_steps = (
        (1e8, 1., 1., 1.),
        (math.nan, 1., 2., 3.),
        (math.nan,) * 4,
        (math.inf, 2., 3., 4.),
        (16., 8., 4., 2.),
    )
    logical = tuple(
        tuple((Chunk(f"case-{rank}", step * 16, (step + 1) * 16),)
              for step in range(len(loss_steps)))
        for rank in range(4)
    )
    scores = {batch[0]: loss_steps[step][rank]
              for rank, batches in enumerate(logical) for step, batch in enumerate(batches)}
    physical = _redistribute(logical, world_size, 4 // world_size)
    rank_rows = [
        [[(ref, {}, scores[ref], float(ref.start)) for ref in batch] for batch in batches]
        for batches in physical
    ]
    measurements, aggregates = {}, []

    def record_measurement(evaluation_id, version_id, sample_id, value):
        json_bytes(value)
        measurements[sample_id] = value

    def record_aggregate(evaluation_id, ordinal, value, references):
        json_bytes(value)
        aggregates.append((ordinal, value, references))

    monkeypatch.setattr(evaluate.runtime, "stop_requested", lambda: False)
    monkeypatch.setattr(evaluate.runtime, "record_measurement", record_measurement)
    monkeypatch.setattr(evaluate.runtime, "record_aggregate", record_aggregate)
    metrics = evaluate.record_validation(1, "recipes", rank_rows, logical, "cpu")
    assert metrics["loss"] == (25000000.0 + 2.0 + 7.5) / 3
    assert metrics["si_snr"] == 32.0
    assert metrics["count"] == 20
    assert metrics["reporter"]["invalid_steps"] == {"loss": 2, "si_snr": 0}
    ordinal, aggregate, references = aggregates[0]
    assert ordinal == 0 and aggregate == metrics
    assert references == [{"version_id": "recipes", "sample_id": f"case-{rank}"} for rank in range(4)]
    assert measurements["case-0"]["chunks"][1]["nonfinite"] == {"loss": "nan"}
    assert measurements["case-0"]["chunks"][3]["nonfinite"] == {"loss": "inf"}
    for logical_rank in range(4):
        chunks = measurements[f"case-{logical_rank}"]["chunks"]
        assert [chunk["step"] for chunk in chunks] == [1, 2, 3, 4, 5]
        assert {chunk["logical_rank"] for chunk in chunks} == {logical_rank}
        assert {chunk["rank"] for chunk in chunks} == {logical_rank // (4 // world_size)}


def test_reporter_has_nan_when_no_finite_step_remains():
    values = torch.tensor([
        [[[math.nan, 2.]], [[math.nan, 2.]], [[math.nan, 2.]], [[math.nan, 2.]]],
        [[[math.inf, 3.]], [[math.nan, 3.]], [[math.nan, 3.]], [[-math.inf, 3.]]],
        [[[math.inf, 4.]], [[100., 4.]], [[math.nan, 4.]], [[math.nan, 4.]]],
    ], dtype=torch.float32)
    with pytest.warns(UserWarning, match="No valid .* statistics for loss"):
        metrics = evaluate.validation_report(values)
    assert math.isnan(metrics["loss"])
    assert metrics["reporter"]["invalid_steps"] == {"loss": 3, "si_snr": 0}
    assert metrics["si_snr"] == 3.


def test_reporter_accumulates_in_published_python_order():
    values = torch.tensor([
        [[[1., 2. ** 50]]] * 4,
        [[[2., 0.001]]] * 4,
        [[[3., -(2. ** 50)]]] * 4,
    ], dtype=torch.float32)
    metrics = evaluate.validation_report(values)
    assert metrics["loss"] == 2.0
    assert metrics["si_snr"] == 0.0


def test_reporter_nan_is_recorded_as_null(monkeypatch):
    refs = tuple(Chunk(f"case-{rank}", 0, 16) for rank in range(4))
    logical = tuple(((ref,),) for ref in refs)
    rows = [[[(ref, {}, math.nan, 2.)]] for ref in refs]
    aggregates = []
    monkeypatch.setattr(evaluate.runtime, "stop_requested", lambda: False)
    monkeypatch.setattr(evaluate.runtime, "record_measurement", lambda *args: json_bytes(args[3]))
    monkeypatch.setattr(evaluate.runtime, "record_aggregate", lambda *args: aggregates.append(args[2]))
    with pytest.warns(UserWarning, match="No valid .* statistics for loss"):
        metrics = evaluate.record_validation(1, "recipes", rows, logical, "cpu")
    assert math.isnan(metrics["loss"])
    assert metrics["si_snr"] == 2.
    aggregate, = aggregates
    json_bytes(aggregate)
    assert aggregate["loss"] is None
    assert aggregate["nonfinite"] == {"loss": "nan"}


def test_validation_total_loss_includes_zero_weight_nonfinite_monitor(monkeypatch):
    refs = tuple(Chunk(f"case-{index}", 0, 4) for index in range(4))
    waveforms = torch.zeros(4, 4, dtype=torch.float32)
    scores = torch.tensor([2., math.nan, math.inf, -math.inf], dtype=torch.float32)
    monkeypatch.setattr(evaluate, "per_sample_si_snr", lambda estimate, clean: scores)

    class Objective:
        def per_sample(self, estimate, clean):
            assert not torch.is_autocast_enabled("cpu")
            return torch.ones(4, dtype=torch.float32)

    with torch.autocast("cpu", enabled=True):
        rows = evaluate.measure_chunks(
            lambda noisy: noisy, refs, lambda _: (waveforms, waveforms, [{}] * 4), Objective(),
        )
    assert rows[0][2:] == (1., 2.)
    assert all(math.isnan(row[2]) for row in rows[1:])
    assert math.isnan(rows[1][3])
    assert rows[2][3] == math.inf and rows[3][3] == -math.inf
