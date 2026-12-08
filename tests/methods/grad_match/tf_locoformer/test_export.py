import io
from collections import defaultdict
from hashlib import sha256
from itertools import count

import pytest

from automl.experiment.state import encode_states, json_bytes
from automl.experiment.values import Result


torch = pytest.importorskip("torch")

from methods.grad_match.tf_locoformer.v1.export import averaged_weights, selected_checkpoints


class History:
    """A small fixture for the public read records used by export."""

    def __init__(self):
        self.runs = {}
        self.lists = defaultdict(list)
        self.records = {}
        self.evaluation_ids = count(1)

    def run(self, run_id, *, parent=None, checkpoint=None, version="full", settings=None, plan="train"):
        self.runs[run_id] = {"run_id": run_id, "origin_run_id": parent, "link_checkpoint_id": checkpoint,
                             "link_kind": "continuation" if parent is not None else None, "plan": plan}
        settings = settings if settings is not None else {"validation_protocol": "official"}
        identity = json_bytes({"dataset_version": version, "settings_sha256": sha256(json_bytes(settings)).hexdigest()})
        self.lists["logs", run_id].append({"name": "tf-locoformer/replay", "log_id": run_id})
        self.records["log", run_id] = Result({"digest": "replay"}, {"replay": identity})

    def checkpoint(self, run, checkpoint, epoch, *, ordinal=None, phase="validation", weight=None):
        point = {"run_id": run, "checkpoint_id": checkpoint, "ordinal": epoch if ordinal is None else ordinal,
                 "state_digest": "state", "progress": {"epoch": epoch, "phase": phase}}
        self.lists["checkpoints", run].append(point)
        model = io.BytesIO()
        torch.save({"weight": torch.tensor(float(epoch if weight is None else weight))}, model)
        state = encode_states({"model": model.getvalue()}, {}, point["progress"])
        self.records["checkpoint", checkpoint] = Result(point, {"state": state})

    def evaluated(self, run, checkpoint, epoch, loss, *, stage="train", outcome="returned"):
        evaluation_id = next(self.evaluation_ids)
        self.lists["evaluations", run].append({"evaluation_id": evaluation_id, "ordinal": epoch,
                                                "input_checkpoint_id": checkpoint})
        self.lists["evaluation_calls", run].append({"evaluation_call_id": evaluation_id, "stage": stage,
                                                     "outcome": outcome})
        self.lists["aggregates", evaluation_id].append({"evaluation_call_id": evaluation_id, "ordinal": 0,
                                                        "value": {"split": "valid", "loss": loss}})

    def validated(self, run, checkpoint, epoch, loss, **kwargs):
        self.checkpoint(run, checkpoint, epoch, **kwargs)
        self.evaluated(run, checkpoint, epoch, loss)

    def read(self, *, record, run_id=None, limit=None, after=None, through=None, **selectors):
        if record == "runs":
            return Result({record: [row for key, row in sorted(self.runs.items()) if after < key <= through][:limit]})
        owner = run_id if run_id is not None else next(iter(selectors.values()))
        if (record, owner) in self.records:
            return self.records[record, owner]
        return Result({record: self.lists[record, owner][:limit]})


def test_export_includes_ancestors_when_child_alone_has_five_scores():
    store = History()
    store.run(1)
    store.validated(1, 10, 1, 0.5)
    store.checkpoint(1, 11, 1, ordinal=2, phase="epoch_end")
    store.validated(1, 12, 2, 0.001, ordinal=3)  # Published past the chosen boundary.
    store.run(2, parent=1, checkpoint=11)
    store.validated(2, 13, 2, 4.0)
    store.validated(2, 14, 3, 0.002)  # Another independent boundary to apply.
    store.run(3, parent=2, checkpoint=13)
    for epoch, loss in enumerate([1.0, 1.0, 2.0, 3.0, 5.0], 3):
        store.validated(3, 20 + epoch, epoch, loss)
    store.run(4, parent=1, checkpoint=11)
    store.validated(4, 39, 2, 0.0001)  # Sibling branch.

    selected = selected_checkpoints(store, 3, 5)
    assert selected == [10, 23, 24, 25, 26]
    assert averaged_weights(store, selected)["weight"].item() == pytest.approx((1 + 3 + 4 + 5 + 6) / 5)


@pytest.mark.parametrize("change", [{"version": "subset"}, {"settings": {"validation_protocol": "old"}}])
def test_export_stops_at_incompatible_run_even_with_matching_earlier_ancestor(change):
    store = History()
    store.run(1)
    store.validated(1, 10, 1, 0.1)
    store.run(2, parent=1, checkpoint=10, **change)
    store.validated(2, 20, 2, 0.01)
    store.run(3, parent=2, checkpoint=20)
    store.validated(3, 30, 3, 1.0)

    assert selected_checkpoints(store, 3, 5) == [30]


def test_export_replaces_repeated_epoch_and_ignores_incomplete_or_post_training_calls():
    store = History()
    store.run(1)
    store.validated(1, 10, 1, 0.1)
    store.run(2, parent=1, checkpoint=10, plan="train_then_evaluate")
    store.validated(2, 20, 1, 1.0)
    store.checkpoint(2, 21, 2)
    store.evaluated(2, 21, 2, 0.01, outcome="unconfirmed")
    store.evaluated(2, 21, 2, 0.01, stage="evaluate")
    store.validated(2, 22, 3, 0.5)

    assert selected_checkpoints(store, 2, 2) == [22, 20]
    assert selected_checkpoints(store, 2, 5) == [22]


def test_export_uses_reporter_sort_order_when_an_epoch_has_no_finite_loss():
    store = History()
    store.run(1)
    store.validated(1, 10, 1, 2.0)
    store.run(2, parent=1, checkpoint=10)
    store.validated(2, 20, 2, None)
    store.validated(2, 21, 3, 1.0)

    # The pinned Reporter's key-only stable sort keeps this sequence unchanged.
    assert selected_checkpoints(store, 2, 3) == [10, 20, 21]


def test_export_accepts_a_standalone_validation_run():
    store = History()
    store.run(2, plan="evaluate")
    store.evaluated(2, 20, 0, 1.0, stage="evaluate")

    assert selected_checkpoints(store, 2, 5) == [20]
