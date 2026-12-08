import json
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from automl import runtime
from automl.experiment.state import decode_states
from methods.grad_match.tf_locoformer.v1 import train
from methods.grad_match.tf_locoformer.v1.data import Chunk


class _InvalidGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad * math.inf


class _Model:
    def __init__(self, weight=0.5):
        self.network = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.network.weight.fill_(weight)

    def state_dict(self):
        return {"weight": self.network.weight.item()}


@pytest.fixture
def fit_factory(monkeypatch):
    def monitor(estimate, clean):
        value = math.nan if torch.any(clean == 2) else 1.0
        return estimate.new_full((len(estimate),), value)

    def objective(estimate, clean):
        loss = estimate.sum(dim=-1)
        return _InvalidGradient.apply(loss) if torch.any(clean == 1) else loss

    def create(batches, *, checkpoint=None, max_epochs=4, patience=1):
        state = decode_states(checkpoint) if checkpoint is not None else None
        model = _Model(**state["models"]["model"]) if state is not None else _Model()
        settings = train._Settings(device="cpu", global_batch_size=len(batches[0]), max_epochs=max_epochs,
                                   warmup_steps=4, early_stopping_patience=patience)
        data = SimpleNamespace(training_batches=lambda epoch, world, size: [batches])
        fit = train._Fit(model, data, "fixture", None, None, "trainer", settings,
                         0, torch.device("cpu"), state["training"] if state is not None else None)

        def waveforms(refs):
            ref, = refs
            flag = {"finite": 0, "invalid_gradient": 1, "invalid_monitor": 2}[ref.sample_id]
            return torch.ones(1, 1), torch.full((1, 1), flag), [None]

        fit.objective = SimpleNamespace(per_sample=objective)
        fit._waveforms = waveforms
        fit._record_validation = lambda *_: None
        progress = state["progress"] if state is not None else fit._progress(1, 0, 0, "train")
        return fit, progress

    monkeypatch.setattr(train, "per_sample_si_snr", monitor)
    return create


@pytest.fixture
def records(monkeypatch):
    checkpoints, usages, logs = [], [], {}

    def checkpoint(ordinal, progress, state, extents):
        checkpoints.append((progress, state, extents))
        return len(checkpoints)

    def usage(process, position, version, sample_id, conditions):
        usages.append((process, position, conditions))

    monkeypatch.setattr(runtime, "record_checkpoint", checkpoint)
    monkeypatch.setattr(runtime, "record_usage", usage)
    monkeypatch.setattr(runtime, "record_log", lambda name, content: logs.setdefault(name, json.loads(content)))
    monkeypatch.setattr(runtime, "stop_requested", lambda: False)
    return checkpoints, usages, logs


def test_only_nonfinite_gradient_norm_skips_update(fit_factory, records, monkeypatch):
    batches = [(Chunk(kind, 0, 1),) for kind in ("invalid_gradient", "invalid_monitor", "finite")]
    fit, progress = fit_factory(batches, max_epochs=1)
    fit._validate = lambda *_: {"loss": 1.0}
    fit.run(progress, {})

    checkpoints, usages, logs = records
    skipped = logs["train_skipped/1/1"]
    assert skipped["loss"] == 0.5
    assert skipped["step"] == 0 and skipped["batch"] == 1
    assert skipped["skip_reason"] == "nonfinite_gradient_norm"
    assert skipped["grad_norm"] is None and skipped["nonfinite"] == {"grad_norm": "inf"}
    assert skipped["scheduled_learning_rate"] == skipped["learning_rate"] == 0.001
    assert logs["train/1"]["loss"] is None and logs["train/1"]["update_applied"]
    assert logs["train/1"]["nonfinite"] == {"loss": "nan", "si_sdr_loss": "nan"}
    assert logs["train/1"]["learning_rate"] == 0.001
    assert logs["train/2"]["learning_rate"] == 0.001 / 4
    assert [row[1] for row in usages] == [1, 2, 3]
    assert usages[0][2]["update_applied"] is False
    assert logs["train_epoch/1"] == {"epoch": 1, "batches": 3, "updates": 2,
                                      "skipped_updates": 1, "stop_reason": None}
    assert checkpoints[-1][0] == fit._progress(1, 3, 2, "epoch_end")
    assert fit.scheduler.step_num == fit.optimizer.state[fit.network.weight]["step"].item() == 2

    def io_error(_):
        raise OSError("waveform read failed")

    monkeypatch.setattr(fit, "_waveforms", io_error)
    with pytest.raises(OSError, match="waveform read failed"):
        fit._update(batches[0])


def test_all_invalid_epoch_still_validates_and_stops_after_resume(fit_factory, records, monkeypatch):
    checkpoints, usages, logs = records
    batches = [(Chunk("invalid_gradient", offset, offset + 1),) for offset in range(2)]
    fit, progress = fit_factory(batches)
    monkeypatch.setattr(runtime, "stop_requested", lambda: len(usages) == 1)
    with pytest.raises(runtime.Interrupted):
        fit.run(progress, {})
    progress, state, extents = checkpoints[-1]
    assert progress == fit._progress(1, 1, 0, "train")
    assert extents == [{"process": 0, "end_position": 1}]

    resumed, progress = fit_factory(batches, checkpoint=state)
    monkeypatch.setattr(runtime, "stop_requested", lambda: False)
    resumed._validate = lambda *_: {"loss": math.nan}
    resumed.run(progress, {})

    assert resumed.scheduler.step_num == 0 and not resumed.optimizer.state
    assert resumed.scheduler.last_epoch == 1 and resumed.scheduler.num_bad_epochs == 1
    assert math.isnan(resumed.validation_losses[0])
    assert len(usages) == 2
    assert checkpoints[-1][0] == fit._progress(1, 2, 0, "epoch_end")
    assert logs["train_epoch/1"]["stop_reason"] == "all_gradient_norms_nonfinite"
    assert logs["train_epoch/1"]["skipped_updates"] == 2
    assert resumed.network.weight.item() == 0.5

    # An explicit continuation from the saved end of a stopped epoch starts the next epoch.
    good_batches = [(Chunk("finite", 0, 1),)]
    restarted, progress = fit_factory(good_batches, checkpoint=checkpoints[-1][1], max_epochs=2)
    restarted._validate = lambda *_: {"loss": 1.0}
    restarted.run(progress, {})
    assert restarted.scheduler.step_num == 1
    assert checkpoints[-1][0] == fit._progress(2, 1, 1, "epoch_end")


def test_partly_invalid_monitor_is_omitted_by_logical_rank(fit_factory, records):
    batches = [tuple(Chunk(kind, 0, 1) for kind in ("finite", "invalid_monitor", "finite", "finite"))]
    fit, progress = fit_factory(batches, max_epochs=1)
    fit.data.recipe_world_size = 4
    fit._validate = lambda *_: {"loss": 1.0}
    fit.run(progress, {})

    _, usages, logs = records
    assert len(usages) == 4
    assert logs["train/1"]["loss"] == 0.5 and logs["train/1"]["si_sdr_loss"] == -1.0
    assert logs["train/1"]["grad_norm"] == 1.0


def test_reporter_nan_order_controls_early_stop_after_resume(fit_factory, records):
    checkpoints, _, logs = records
    batches = [(Chunk("finite", 0, 1),)]

    def validate(epoch, checkpoint):
        return {"loss": (10.0, math.nan, 5.0)[epoch - 1]}

    fit, progress = fit_factory(batches, max_epochs=2)
    fit._validate = validate
    fit.run(progress, {})
    assert fit.scheduler.num_bad_epochs == 1
    assert logs["train_epoch/2"]["stop_reason"] is None

    resumed, progress = fit_factory(batches, checkpoint=checkpoints[-1][1])
    resumed._validate = validate
    resumed.run(progress, {})
    # Stable Reporter sorting leaves the initial 10 ahead of NaN and 5 in this sequence.
    assert logs["train_epoch/3"]["stop_reason"] == "early_stopping"
    assert resumed.scheduler.best == 5.0 and resumed.scheduler.num_bad_epochs == 0
    assert checkpoints[-1][0] == fit._progress(3, 1, 3, "epoch_end")
