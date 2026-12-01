"""Exercise transactions and verify provenance independently of worker timing."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment.errors import ExperimentError
from automl.experiment.store import Store


@pytest.fixture
def store():
    base = Path("data/mock/store")
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as directory:
        yield Store(directory)


def test_verify_keeps_origin_after_delete_and_checks_copy_and_order(store):
    from automl.dataset import usage
    from automl.experiment.runtime import RunContext
    from automl.experiment.state import encode_states

    states = encode_states({"model": {"trained": True}}, {}, {"step": 1})
    files = store.artifacts
    with store.transaction(write=True) as db:
        # The branch and the consumed input have different (legitimate) origins.
        parent = store.create_run(db, store.create_branch(db), {"plan": ["train"]})
        producer = store.create_run(db, store.create_branch(db), {"plan": ["train"]},
                                    source_id="a" * 64, manifest_sha256="b" * 64)
        points = []
        for _ in range(2):
            point = files.save(db, producer, "checkpoint", {"states": states}, order=1,
                               details={"progress": {"step": 1}, "model_names": ["model"], "usage_range": 0,
                                        "dataset_versions": {}})
            usage.commit(db, producer, point, 0)
            points.append(point)
        cp, identical_sibling = points
        branch = store.create_branch(db, origin_run=parent)
        child = store.create_run(db, branch, {"plan": ["train"]}, mode="train",
                                 initial_checkpoint=cp, checkpoint_reference=cp, initial_state_kind="checkpoint",
                                 initial_checkpoint_run=producer)
        copied = files.save(db, child, "input_checkpoint", {"states": files.path(db, cp, "states")},
                            details=files.input_identity(files.get(db, cp), cp, store.run(db, producer)))
        store.update_run(db, child, input_checkpoint_artifact=copied)

    # Initialization can reconstruct a model with a different state layout.
    RunContext(store, child).start_training({"retained": True}, {"optimizer": "new"}, {"step": 0})
    with store.transaction(write=True) as db:
        store.stage(db, child, "train", "succeeded")
        store.finish(db, child, "succeeded")
    with store.transaction() as db:
        source = files.path(db, cp, "states")
    source.write_bytes(b"damaged source")
    assert any(issue.get("item") == "input_checkpoint_artifact" for issue in store.verify(child)["issues"])
    source.write_bytes(states)
    assert files.delete(cp)["result"] == "deleted"
    assert store.verify()["issues"] == store.verify(child)["issues"] == []
    with store.transaction(write=True) as db:
        store.update_run(db, child, initial_checkpoint=identical_sibling)
    for scope in (None, child):
        assert any(issue.get("artifact_id") == copied for issue in store.verify(scope)["issues"])
    with store.transaction(write=True) as db:
        store.update_run(db, child, initial_checkpoint=cp)
        store.update_run(db, producer, source_id="c" * 64)
    assert any(issue.get("artifact_id") == copied for issue in store.verify(child)["issues"])
    with store.transaction(write=True) as db:
        store.update_run(db, producer, source_id="a" * 64)
        payload = store._events(db, child, kinds=("start_state_saved",))[0]["payload"]
        files.path(db, copied, "states").write_bytes(b"wrong")
        db.execute("DELETE FROM events WHERE run_id=? AND kind='start_state_saved'", (child,))
        store.event(db, child, "start_state_saved", payload)
    issues = store.verify(child)["issues"]
    assert {issue["run_id"] for issue in issues} == {child}
    assert any(issue.get("artifact_id") == copied for issue in issues)
    assert any(issue.get("stage") == "train" for issue in issues)


def test_read_only_and_tracking_snapshots(store):
    with store.transaction(write=True) as db:
        run = store.create_run(db, store.create_branch(db), {"plan": ["evaluate"]})
    revision = store.tracking_revisions()[run]
    observer = Store(store.root, read_only=True)
    assert observer.project_id == store.project_id
    with pytest.raises(ExperimentError):
        with observer.transaction(write=True):
            pass
    with store.transaction(write=True) as db:
        store.event(db, run, "note", {"message": "recorded"})
    snapshot = observer.tracking_snapshot(run)
    assert snapshot["revision"] > revision
    assert snapshot["events"][-1]["payload"] == {"message": "recorded"}
    assert snapshot["runs"][0]["stages"] == {"evaluate": "pending"}


def test_verify_detects_missing_committed_use_alongside_damaged_run(store):
    from automl.dataset import usage

    with store.transaction(write=True) as db:
        first = store.create_run(db, store.create_branch(db), {"plan": ["train"]})
        second = store.create_run(db, store.create_branch(db), {"plan": ["evaluate"]})
        usage.add(db, first, usage_id="sample-1", position=1, sample_ids=["s"], dataset_version="v1")
        from automl.experiment.state import encode_states
        states = encode_states({"model": b"content"}, {}, {"step": 1})
        checkpoint = store.artifacts.save(db, first, "checkpoint", {"states": states}, order=1,
                                          details={"usage_range": 1, "progress": {"step": 1},
                                                   "model_names": ["model"], "dataset_versions": {}})
        usage.commit(db, first, checkpoint, 1)
    assert not store.verify()["issues"]
    with store.transaction(write=True) as db:
        db.execute("DELETE FROM dataset_usage WHERE run_id=?", (first,))
        db.execute("UPDATE runs SET record='broken JSON' WHERE id=?", (second,))
    issues = store.verify()["issues"]
    assert {(issue["run_id"], issue["item"]) for issue in issues} == {
        (first, "usage_range"), (second, "run_record")
    }
    assert any(issue.get("artifact_id") == checkpoint for issue in issues)
