import errno
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread

import pytest

from automl.experiment import Error, Store
from automl.experiment import database as storage
from automl.experiment.manager import DatabaseError

from .support import component, evaluator, training


_PROBE = """
from automl import runtime
from fixture_components import rendezvous

rendezvous("component-import")

class Trainer:
    def __init__(self, settings):
        pass

    def run(self, components):
        runtime.record_log("source-marker", b"prepared")
"""


def _gated_components(workspace):
    source = workspace.project / "src" / "probe.py"
    source.write_text(_PROBE, encoding="utf-8")
    components = training()
    components[0]["class_name"] = "probe.Trainer"
    return source, components


def test_import_does_not_block_other_writes_and_runs_the_checked_archive(workspace):
    active = workspace.start(components=training({"construct_gate": "active-child"}))
    workspace.entered("active-child", run_id=active)
    source, components = _gated_components(workspace)
    with ThreadPoolExecutor(max_workers=2) as clients:
        preparing = clients.submit(workspace.start, request_id="slow", components=components)
        try:
            workspace.entered("component-import")
            source.write_text(_PROBE.replace('b"prepared"', 'b"changed"'), encoding="utf-8")
            workspace.release("active-child")
            judgment = clients.submit(workspace.store.judge, request_id="during", body="Independent write")
            assert judgment.result(timeout=10).payload["judgment_id"] == 1
            assert workspace.reader.wait(run_id=active, timeout=10).payload["state"] == "succeeded"
            assert workspace.checkpoint(active) >= 1
            assert [row["run_id"] for row in workspace.reader.read(record="runs").payload["runs"]] == [active]
        finally:
            workspace.release("component-import")
        run_id = preparing.result(timeout=20)
    workspace.wait(run_id)
    assert workspace.log(run_id, "source-marker") == b"prepared"


def test_request_id_is_rechecked_after_preparation(workspace):
    source, components = _gated_components(workspace)
    with ThreadPoolExecutor(max_workers=2) as clients:
        preparing = clients.submit(workspace.start, request_id="same", components=components)
        try:
            workspace.entered("component-import")
            source.write_text(
                _PROBE.replace('rendezvous("component-import")', '').replace('b"prepared"', 'b"winner"'),
                encoding="utf-8",
            )
            competing = clients.submit(workspace.start, request_id="same", components=components)
            winner = competing.result(timeout=10)
        finally:
            workspace.release("component-import")
        assert preparing.result(timeout=20) == winner
    workspace.wait(winner)
    assert workspace.log(winner, "source-marker") == b"winner"
    runs = workspace.reader.read(record="runs").payload["runs"]
    assert [run["run_id"] for run in runs] == [winner]


def test_continuation_input_is_rechecked_after_import(workspace):
    parent = workspace.start()
    workspace.wait(parent)
    checkpoint = workspace.checkpoint(parent)
    _, components = _gated_components(workspace)
    with ThreadPoolExecutor(max_workers=2) as clients:
        preparing = clients.submit(
            workspace.start, request_id="continuation", components=components,
            origin_run_id=parent, link_kind="continuation", link_checkpoint_id=checkpoint,
        )
        try:
            workspace.entered("component-import")
            deleting = clients.submit(
                workspace.store.delete_checkpoint_state, request_id="delete", checkpoint_id=checkpoint,
            )
            assert deleting.result(timeout=10).payload == {"checkpoint_id": checkpoint}
        finally:
            workspace.release("component-import")
        with pytest.raises(Error) as rejected:
            preparing.result(timeout=20)
    assert rejected.value.acceptance == "rejected"
    assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint).payload["state_digest"] is None
    assert [run["run_id"] for run in workspace.reader.read(record="runs").payload["runs"]] == [parent]
    workspace.wait(workspace.start(request_id="continuation"))


def test_comparing_a_retained_source_does_not_block_writes(workspace, monkeypatch):
    parent = workspace.start()
    workspace.wait(parent)
    source_digest = workspace.reader.read(record="run", run_id=parent).payload["source_digest"]
    entered, release = Event(), Event()
    real_observe = storage.Database.observe_blob
    caller = current_thread()

    def block_comparison(database, digest):
        if current_thread() is not caller and digest == source_digest:
            entered.set()
            assert release.wait(15)
        return real_observe(database, digest)

    monkeypatch.setattr(storage.Database, "observe_blob", block_comparison)
    with ThreadPoolExecutor(max_workers=2) as clients:
        preparing = clients.submit(workspace.start, request_id="same-source")
        try:
            assert entered.wait(10)
            judgment = clients.submit(workspace.store.judge, request_id="during", body="Independent write")
            assert judgment.result(timeout=10).payload["judgment_id"] == 1
        finally:
            release.set()
        run_id = preparing.result(timeout=20)
    workspace.wait(run_id)
    assert workspace.reader.read(record="run", run_id=run_id).payload["source_digest"] == source_digest


def test_preparing_prediction_bytes_does_not_block_writes(workspace, monkeypatch):
    workspace.store.judge(request_id="initialize", body="Create the store")
    data = b"imported prediction"
    entered, release = Event(), Event()
    real_prepare = storage.Database.prepare_blob

    def block_prediction(database, content):
        if content == data:
            entered.set()
            assert release.wait(15)
        return real_prepare(database, content)

    monkeypatch.setattr(storage.Database, "prepare_blob", block_prediction)
    prediction = {
        "component_name": "predictions", "version_id": "imported", "sample_id": "sample",
        "split": "evaluate", "content": data,
    }
    with ThreadPoolExecutor(max_workers=2) as clients:
        preparing = clients.submit(
            workspace.start, request_id="import", plan="evaluate", prediction=prediction,
            components=[component("predictions", "data"), evaluator("read", measure=True, prediction_sample="sample")],
        )
        try:
            assert entered.wait(10)
            judgment = clients.submit(workspace.store.judge, request_id="during", body="Independent write")
            assert judgment.result(timeout=10).payload["judgment_id"] == 2
            assert workspace.reader.read(record="versions").payload["versions"] == []
        finally:
            release.set()
        run_id = preparing.result(timeout=20)
    workspace.wait(run_id)
    sample = workspace.reader.read(record="sample", version_id="imported", sample_id="sample")
    assert sample.blobs[sample.payload["digest"]] == data
    result, = workspace.reader.read(record="evaluations", run_id=run_id).payload["evaluations"]
    output = workspace.reader.read(record="evaluation_blob", evaluation_id=result["evaluation_id"], name="echo/read")
    assert output.blobs[output.payload["digest"]] == data


@pytest.mark.parametrize(
    "boundary,code,acceptance",
    [("before", "invalid_store", "rejected"),
     ("before-parent-sync", "invalid_store", "rejected"),
     ("after", "durability_error", "accepted"),
     ("unreadable", "acceptance_unknown", "unknown")],
)
def test_first_publication_reports_acceptance_and_replays_once(workspace, monkeypatch, boundary, code, acceptance):
    database = storage.Database(workspace.directory)
    path = database.path
    real_sync, real_connect = storage.sync_path, storage.Database._connect
    failure_injected = False

    def fail_sync(target):
        nonlocal failure_injected
        before = not path.exists() and (
            (boundary == "before" and target == workspace.directory / "blobs")
            or (boundary == "before-parent-sync" and target == workspace.directory.parent)
        )
        after = boundary in {"after", "unreadable"} and target == workspace.directory and path.exists()
        if before or after:
            failure_injected = True
            raise OSError(errno.EIO, "injected synchronization error")
        real_sync(target)

    def connect(database, target, *, write, **options):
        if failure_injected and boundary == "unreadable" and target == path and not write:
            raise DatabaseError("injected verification error")
        return real_connect(database, target, write=write, **options)

    with monkeypatch.context() as faults:
        faults.setattr(storage, "sync_path", fail_sync)
        faults.setattr(storage.Database, "_connect", connect)
        with pytest.raises(Error) as error:
            workspace.start(request_id="first")
        assert failure_injected
        reply = error.value.as_dict()
        assert (reply["code"], reply["acceptance"], reply["request_id"], reply["operation"]) == (
            code, acceptance, "first", "start",
        )
        if boundary.startswith("before"):
            assert not path.exists() and "result" not in reply
            with pytest.raises(Error) as retry:
                workspace.start(request_id="first")
            assert retry.value.acceptance == "rejected"
            assert not path.exists()
        elif boundary == "after":
            assert reply["result"] == {"run_id": 1}
            with pytest.raises(Error) as retry:
                workspace.start(request_id="first")
            assert (retry.value.code, retry.value.acceptance, retry.value.result) == (
                "durability_error", "accepted", {"run_id": 1},
            )
        else:
            assert path.exists() and "result" not in reply

    independent = Store(workspace.directory, read_only=True)
    if not boundary.startswith("before"):
        assert independent.wait(run_id=1, timeout=15).payload["state"] == "succeeded"
        record = independent.read(record="run", run_id=1)
        assert record.blobs[record.payload["source_digest"]]
    corrected = {"components": training({"state": "corrected"})} if boundary.startswith("before") else {}
    run_id = workspace.start(request_id="first", **corrected)
    assert run_id == 1
    assert not database._bootstrap_marker.exists()
    workspace.wait(run_id)
    assert [run["run_id"] for run in independent.read(record="runs").payload["runs"]] == [run_id]
    assert independent.read(record="checkpoints", run_id=run_id).payload["checkpoints"][0]["ordinal"] == 1
    with pytest.raises(Error) as conflict:
        workspace.start(request_id="first", components=training({"state": "conflicting"}))
    assert conflict.value.code == "request_conflict"
