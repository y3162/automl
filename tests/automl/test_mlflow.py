import json
import select
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from automl.experiment import Experiment, ExperimentError
from automl.experiment.runtime import RunContext
from automl.experiment.store import Store
from automl.mlflow import decode_metric_key, main, sync


@pytest.fixture(autouse=True)
def local_tracking_connections(monkeypatch):
    # Release each SQLite descriptor before deleting this case on network filesystems.
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")


def test_default_tracker_is_isolated_per_mock_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    monkeypatch.chdir(tmp_path)
    mock = tmp_path / "data" / "mock"
    stores = [Store(mock / "store" / case) for case in ("baseline", "candidate")]
    for store in stores:
        main(["--root", str(store.root)])

    for store in stores:
        work = mock / "work" / store.root.name / "mlflow"
        assert (work / "tracking.db").is_file()
        client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{work}/tracking.db")
        experiment = client.get_experiment_by_name("AutoML")
        assert experiment.tags["automl.project_id"] == store.project_id
        assert experiment.artifact_location == (work / "artifacts").as_uri()
    assert not (mock / "store" / "work").exists()


def test_export_retry_and_projection_rebuild(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    monkeypatch.chdir(tmp_path)
    original = tmp_path / "original"
    original.mkdir()
    recipe = Path(__file__).resolve().parents[2] / "tests/examples/xor/legacy/full_batch.yaml"
    config = yaml.safe_load(recipe.read_bytes())
    config["components"]["dataset"]["settings"]["path"] = "samples.csv"
    config["components"]["trainer"]["settings"].update(rounds=1, save_every=1)
    (original / "samples.csv").write_text(
        "sample_id,x1,x2,label\n0,1,1,0\n1,-1,1,1\n80,1,-1,1\n104,1,1,0\n"
    )
    (original / "train.yaml").write_text(yaml.safe_dump(config))

    source = Experiment(original / "data/store", source=original)
    run = source.start(source.branch(), "train.yaml")
    status = source.wait(run, timeout=60)
    assert status["status"] == "succeeded", status.get("worker_error") or status.get("error") or status
    history = source.history(run)
    checkpoint, = (a for a in history["artifacts"] if a["kind"] == "checkpoint")
    loss, = (event["payload"]["loss"] for event in history["events"] if event["kind"] == "training_progress")
    project_id = source.store.project_id
    original_eval, = (ev for ev in source.list_evaluations(run, limit=2)["evaluations"] if ev["planned"])
    expected, = source.read_results(run, original_eval["evaluation_id"], limit=2)["results"]

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/display.db")
    artifacts = (tmp_path / "artifacts").as_uri()
    # The tracker stores the metric but the exporter never receives the response.
    log_batch = client.log_batch
    def disconnect(run_id, *, metrics=(), **kwargs):
        log_batch(run_id, metrics=metrics, **kwargs)
        if metrics:
            raise OSError("lost response")

    with monkeypatch.context() as patch:
        patch.setattr(client, "log_batch", disconnect)
        with pytest.raises(OSError, match="lost response"):
            sync(source, client, artifact_location=artifacts)
    experiment = client.get_experiment_by_name("AutoML")
    interrupted, = client.search_runs([experiment.experiment_id])
    assert interrupted.data.tags["automl.sync_state"] == "error"

    mapping = sync(source, client, artifact_location=artifacts)
    assert mapping[run] == interrupted.info.run_id
    assert sync(source, client, artifact_location=artifacts) == mapping
    point, = client.get_metric_history(mapping[run], "train.loss")
    assert (point.step, point.value) == (1, loss)
    recorded = client.get_run(mapping[run])
    assert recorded.data.tags["automl.project_id"] == project_id
    assert recorded.data.tags["automl.sync_state"] == "synced"
    assert recorded.info.status == "FINISHED"

    # Only the quiescent authority is copied. The original live source, CSV,
    # work index and expanded archives all become inaccessible at their paths.
    destination = tmp_path / "restored"
    copied = shutil.copytree(source.root, destination / "data/store")
    original.rename(tmp_path / "offline")
    assert not original.exists()
    work = destination / "data/work"
    assert not work.exists()
    restored = Experiment(copied, source=destination)
    assert restored.store.project_id == project_id
    assert restored.history(run) == history
    for selected in (None, run):
        report = restored.verify(selected)
        assert report["ready"], report["issues"]

    # Run the documented default sync on the new project with an empty tracker.
    main(["--root", str(copied)])
    tracking = work / "mlflow"
    empty_client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tracking}/tracking.db")
    experiment = empty_client.get_experiment_by_name("AutoML")
    rebuilt, = empty_client.search_runs([experiment.experiment_id])
    assert experiment.artifact_location == (tracking / "artifacts").as_uri()
    assert rebuilt.info.status == "FINISHED"
    assert rebuilt.data.params == recorded.data.params
    assert rebuilt.data.metrics == recorded.data.metrics
    assert rebuilt.data.tags["automl.run_id"] == run
    assert rebuilt.data.tags["automl.project_id"] == project_id
    for key in recorded.data.metrics:
        previous = client.get_metric_history(mapping[run], key)
        remade = empty_client.get_metric_history(rebuilt.info.run_id, key)
        assert [(p.step, p.timestamp, p.value) for p in remade] == [
            (p.step, p.timestamp, p.value) for p in previous
        ]
    for artifact in ("config", "lineage"):
        name = f"automl/{artifact}.json"
        original_json = json.loads(Path(client.download_artifacts(mapping[run], name)).read_bytes())
        copied_json = json.loads(Path(empty_client.download_artifacts(rebuilt.info.run_id, name)).read_bytes())
        assert copied_json == original_json

    # Exercise the model and rebuild the derived sample index from retained
    # data. This second run exists only in the restored project.
    repeated = restored.start(restored.branch(), evaluate=checkpoint["id"])
    evaluated = restored.wait(repeated, timeout=60)
    assert evaluated["status"] == "succeeded", evaluated
    assert evaluated["initial_checkpoint"] == checkpoint["id"]
    assert evaluated["dataset_versions"] == status["dataset_versions"]
    evaluation, = restored.list_evaluations(repeated, limit=2)["evaluations"]
    assert evaluation["target"]["model_source_id"] == status["source_id"]
    assert evaluation["complete"]
    result, = restored.read_results(repeated, evaluation["evaluation_id"], limit=2)["results"]
    assert result["result_id"] == "104"
    assert (result["target"], result["value"]) == (expected["target"], expected["value"])


def test_rescoring_lineage_matches_closed_evaluations_after_export_retry(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    exp = Experiment(tmp_path / "store")
    cfg = {"plan": ["evaluate"], "components": {}}
    branch = exp.branch()
    with exp.store.transaction(write=True) as db:
        producer = exp.store.create_run(db, branch, cfg)
    produced, _ = exp.begin_evaluation(producer, {}, {"versions": {"dataset": "fixed-origin"}})
    exp.log_evaluation(producer, produced, "dataset_opened", component="dataset", version="source")
    artifact = RunContext(exp.store, producer, evaluation_id=produced).save_artifact("pred", b"one")
    exp.finish_evaluation(producer, produced, "succeeded", complete=True)
    with exp.store.transaction(write=True) as db:
        exp.store.finish(db, producer, "succeeded")
        run = exp.store.create_run(db, exp.store.create_branch(db), cfg, prediction_artifact=artifact,
                                   prediction_run=producer, versions={"other": "fixed"})
    ids = []
    for version in ("reference-A", "reference-B"):
        eid, _ = exp.begin_evaluation(run, {"prediction_artifact": artifact}, {"versions": {"other": "fixed"}})
        ids.append(eid)
        exp.log_evaluation(run, eid, "dataset_opened", component="dataset", version=version)
        exp.log_evaluation(run, eid, "dataset_split", component="dataset", split="test", version=version)
        exp.record_result(run, eid, "example", {"version": version, "sample_id": "one"}, 1)
        exp.finish_evaluation(run, eid, "succeeded", complete=True)
        with pytest.raises(ExperimentError):
            exp.log_evaluation(run, eid, "dataset_opened", component="dataset", version="late")
        exp.log_evaluation(run, eid, "diagnostic", reason="completed")
    with exp.store.transaction(write=True) as db:
        exp.store.event(db, run, "training_progress", {"step": 2, "loss": .5})
        exp.store.finish(db, run, "succeeded")
    revisions = exp.tracking_revisions()
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/tracking.db")
    mapping = sync(exp, client, artifact_location=(tmp_path / "artifacts").as_uri())
    rid = mapping[run]
    receipt = client.get_run(rid).data.tags["automl.sync_cursor"]
    client.log_dict(rid, {}, "automl/lineage.json")
    log = client.log_dict
    with monkeypatch.context() as patch:
        def interrupted(r, data, path):
            if path.endswith("lineage.json"):
                raise OSError("upload failed")
            return log(r, data, path)
        patch.setattr(client, "log_dict", interrupted)
        with pytest.raises(OSError):
            sync(exp, client)
    partial = client.get_run(rid).data.tags
    assert partial["automl.sync_state"] == "error"
    assert partial["automl.sync_cursor"] == receipt
    assert sync(exp, client) == mapping
    lineage = _artifact(client, rid, "lineage", tmp_path)
    assert lineage["prediction_origin"]["evaluation_id"] == produced
    assert lineage["prediction_origin"]["events"][-1]["payload"]["version"] == "source"
    for eid, version in zip(ids, ("reference-A", "reference-B"), strict=True):
        entry = lineage["evaluations"][eid]
        assert entry["fixed_versions"] == {"other": "fixed"}
        assert entry["opened_versions"] == {"dataset": version}
        assert entry["dataset_events"][1]["split"] == "test"
        api = exp.get_evaluation(run, eid)
        for field in ("fixed_versions", "opened_versions", "dataset_events", "prediction_origin"):
            assert entry[field] == api[field]
        assert entry["measured_targets"] == [{"result_id": "example", "target": {"version": version, "sample_id": "one"}}]
    assert len(client.get_metric_history(rid, "train.loss")) == 1
    assert exp.tracking_revisions() == revisions


def _artifact(client, rid, name, directory):
    path = client.download_artifacts(rid, f"automl/{name}.json", dst_path=str(directory))
    return json.loads(Path(path).read_text())


def _new_run(exp):
    config = {"plan": ["train"], "components": {
        "trainer": {"implementation": "examples.xor.components.learning.FullBatch", "settings": {"rate": 0.1}},
    }}
    branch = exp.branch()
    with exp.store.transaction(write=True) as db:
        return exp.store.create_run(db, branch, config)


def _progress(exp, run, step, loss):
    with exp.store.transaction(write=True) as db:
        return exp.store.event(db, run, "training_progress", {"step": step, "loss": loss})


def _metrics(client, rid):
    return sorted((m.step, m.value, m.timestamp) for m in client.get_metric_history(rid, "train.loss"))


def _projection(client, rid, directory):
    record = client.get_run(rid)
    return {
        "tags": record.data.tags, "status": record.info.status, "parameters": record.data.params,
        "metrics": _metrics(client, rid), "config": _artifact(client, rid, "config", directory),
        "lineage": _artifact(client, rid, "lineage", directory),
    }


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    return mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/display.db")


def test_stale_and_diverged_copies_cannot_overwrite_a_pending_publication(tmp_path, tracker, monkeypatch):
    source = Experiment(tmp_path / "original" / "store")
    run = _new_run(source)
    _progress(source, run, 1, 1.0)
    rid = sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri())[run]
    old = Experiment(shutil.copytree(source.root, tmp_path / "old" / "store"))
    fork = Experiment(shutil.copytree(source.root, tmp_path / "fork" / "store"))
    receipt = tracker.get_run(rid).data.tags["automl.sync_cursor"]
    completed = tracker.get_experiment_by_name("AutoML").tags["automl.completed_head"]
    _progress(source, run, 2, 0.5)
    _progress(fork, run, 2, 0.8)
    assert source.tracking_revisions() == fork.tracking_revisions()

    with monkeypatch.context() as patch:
        log = tracker.log_batch

        def interrupted(run_id, *, metrics=(), **kwargs):
            log(run_id, metrics=metrics, **kwargs)
            if metrics:
                raise OSError("upload failed")

        patch.setattr(tracker, "log_batch", interrupted)
        with pytest.raises(OSError, match="upload failed"):
            sync(source, tracker)
    assert tracker.get_run(rid).data.tags["automl.sync_state"] == "error"
    partial = _projection(tracker, rid, tmp_path)
    project_tags = tracker.get_experiment_by_name("AutoML").tags
    assert partial["tags"]["automl.sync_cursor"] == receipt
    assert project_tags["automl.completed_head"] == completed
    assert project_tags["automl.history_head"] != completed
    for candidate, reason in ((old, "stale"), (fork, "diverged")):
        with pytest.raises(ValueError, match=reason):
            sync(candidate, tracker)
        assert _projection(tracker, rid, tmp_path) == partial
        assert tracker.get_experiment_by_name("AutoML").tags == project_tags

    assert sync(source, tracker)[run] == rid
    complete = _projection(tracker, rid, tmp_path)
    assert [point[1] for point in complete["metrics"]] == [1.0, 0.5]
    _progress(fork, run, 3, 0.7)
    assert fork.tracking_revisions()[run] > source.tracking_revisions()[run]
    project_tags = tracker.get_experiment_by_name("AutoML").tags
    for candidate, reason in ((old, "stale"), (fork, "diverged")):
        with pytest.raises(ValueError, match=reason):
            sync(candidate, tracker, full=True)
        assert _projection(tracker, rid, tmp_path) == complete
        assert tracker.get_experiment_by_name("AutoML").tags == project_tags


def test_missing_run_is_detected_before_exporting_another_run(tmp_path, tracker):
    source = Experiment(tmp_path / "original" / "store")
    first = _new_run(source)
    _progress(source, first, 1, 0.5)
    copy = Experiment(shutil.copytree(source.root, tmp_path / "old" / "store"))
    last = _new_run(source)
    mapping = sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri())
    before = {run: _projection(tracker, mapping[run], tmp_path) for run in (first, last)}

    _progress(copy, first, 2, 0.25)
    with pytest.raises(ValueError, match="stale|diverged|missing"):
        sync(copy, tracker)
    assert {run: _projection(tracker, mapping[run], tmp_path) for run in (first, last)} == before


def _sync_concurrently(root, uri):
    from mlflow import MlflowClient

    exp = Experiment(root)
    client = MlflowClient(tracking_uri=uri)
    print("ready", flush=True)
    if sys.stdin.readline() != "start\n":
        raise RuntimeError("Missing parent start signal")
    try:
        sync(exp, client)
    except ValueError as exc:
        print(json.dumps(str(exc)))
    else:
        print(json.dumps("synced"))


def test_concurrent_first_publication_from_diverged_copies(tmp_path, tracker, monkeypatch):
    source = Experiment(tmp_path / "original" / "store")
    source.store.initialize()
    assert sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri()) == {}
    run = _new_run(source)
    roots = []
    for name, loss in (("left", 0.25), ("right", 0.75)):
        root = shutil.copytree(source.root, tmp_path / name / "store")
        _progress(Experiment(root), run, 1, loss)
        roots.append(root)

    # Coordinate through pipes. Both independent interpreters are at the public
    # entry point before either is released; no SQLite transaction is held.
    workers = {}
    try:
        for root in roots:
            workers[root] = subprocess.Popen(
                [sys.executable, __file__, str(root), tracker.tracking_uri],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            )
        for worker in workers.values():
            assert select.select([worker.stdout], [], [], 60)[0]
            assert worker.stdout.readline().strip() == "ready"
        for worker in workers.values():
            worker.stdin.write("start\n")
            worker.stdin.flush()
        outcomes = {}
        for root, worker in workers.items():
            output, _ = worker.communicate(timeout=60)
            assert worker.returncode == 0
            outcomes[root] = json.loads(output)
    finally:
        for worker in workers.values():
            if worker.poll() is None:
                worker.kill()
            worker.communicate()
    assert sum(value == "synced" for value in outcomes.values()) == 1
    assert sum("diverged" in value for value in outcomes.values()) == 1
    expt_id = tracker.get_experiment_by_name("AutoML").experiment_id
    projected, = tracker.search_runs([expt_id])
    assert projected.data.tags["automl.run_id"] == run
    point, = _metrics(tracker, projected.info.run_id)
    assert point[1] == (0.25 if outcomes[roots[0]] == "synced" else 0.75)

    # The parent never synchronized this run. Its fresh working directory has
    # none of the child process's caches, yet the tracker has the successful boundary.
    winner = next(root for root, result in outcomes.items() if result == "synced")
    restored = Experiment(shutil.copytree(winner, tmp_path / "relocated" / "store"))
    monkeypatch.chdir(restored.root.parent)
    def unexpected_read(*args, **kwargs):
        pytest.fail("A new process re-read an unchanged copied run")
    monkeypatch.setattr(restored.store, "_tracking_snapshot", unexpected_read)
    assert sync(restored, tracker) == {run: projected.info.run_id}


def test_incremental_read_bounds_and_rebuild_match_full(tmp_path, tracker, monkeypatch):
    source = Experiment(tmp_path / "store")
    first, second = _new_run(source), _new_run(source)
    first_event = _progress(source, first, 1, 1.0)
    other_event = _progress(source, second, 1, 0.75)
    detail_reads = []
    snapshot = source.store._tracking_snapshot

    def observed(db, run, *, after=None):
        data = snapshot(db, run, after=after)
        metrics = [e["id"] for e in data["events"] if e["kind"] == "training_progress"]
        detail_reads.append((run, metrics))
        return data

    statements = []
    connect = source.store._connect

    def traced(**kwargs):
        db = connect(**kwargs)
        db.set_trace_callback(lambda sql: statements.append(sql.lower()))
        return db

    monkeypatch.setattr(source.store, "_connect", traced)
    monkeypatch.setattr(source.store, "_tracking_snapshot", observed)
    ids = sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri())
    assert dict(detail_reads) == {first: [first_event], second: [other_event]}
    detail_reads.clear()
    statements.clear()
    assert sync(source, tracker) == ids
    assert detail_reads == []
    assert not any("from events" in sql and ("payload" in sql or "select *" in sql) for sql in statements)

    next_event = _progress(source, first, 2, 0.5)
    other_next = _progress(source, second, 2, 0.25)
    captured = source.store.tracking_project_head()
    later = []
    log = tracker.log_batch
    with monkeypatch.context() as patch:
        def write_after_snapshot(rid, *, metrics=(), **kwargs):
            if rid == ids[first] and metrics:
                later.append(_progress(source, second, 3, 0.125))
            log(rid, metrics=metrics, **kwargs)

        patch.setattr(tracker, "log_batch", write_after_snapshot)
        sync(source, tracker)
    assert detail_reads == [(first, [next_event]), (second, [other_next])]
    assert [step for step, _, _ in _metrics(tracker, ids[first])] == [1, 2]
    assert [step for step, _, _ in _metrics(tracker, ids[second])] == [1, 2]
    assert json.loads(tracker.get_experiment_by_name("AutoML").tags["automl.completed_head"]) == captured
    detail_reads.clear()
    sync(source, tracker)
    assert detail_reads == [(second, later)]
    assert len(later) == 1
    incremental = {run: _projection(tracker, rid, tmp_path) for run, rid in ids.items()}

    for _ in range(2):
        detail_reads.clear()
        assert sync(source, tracker, full=True) == ids
        assert dict(detail_reads) == {first: [first_event, next_event], second: [other_event, other_next, later[0]]}
        assert {run: _projection(tracker, rid, tmp_path) for run, rid in ids.items()} == incremental
    assert not any("from dataset_usage" in sql for sql in statements)


def test_full_repairs_missing_old_data_retries_and_reports_extra_metrics(tmp_path, tracker, monkeypatch):
    source = Experiment(tmp_path / "store")
    run = _new_run(source)
    _progress(source, run, 1, 1.0)
    _progress(source, run, 2, 0.5)
    rid = sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri())[run]
    expected = _projection(tracker, rid, tmp_path)

    # Simulate an incomplete restoration of the disposable tracking database.
    def forget_first_metric():
        with sqlite3.connect(tmp_path / "display.db") as db:
            db.execute("DELETE FROM metrics WHERE run_uuid=? AND key='train.loss' AND step=1", (rid,))

    forget_first_metric()
    with sqlite3.connect(tmp_path / "display.db") as db:
        db.execute("DELETE FROM params WHERE run_uuid=? AND key='trainer.settings.rate'", (rid,))
    tracker.log_dict(rid, {}, "automl/config.json")
    tracker.log_dict(rid, {}, "automl/lineage.json")
    assert [step for step, _, _ in _metrics(tracker, rid)] == [2]
    assert "trainer.settings.rate" not in tracker.get_run(rid).data.params

    with monkeypatch.context() as patch:
        log = tracker.log_dict

        def fail(r, data, path):
            if path == "automl/lineage.json":
                raise OSError("full interrupted")
            log(r, data, path)

        patch.setattr(tracker, "log_dict", fail)
        with pytest.raises(OSError, match="full interrupted"):
            sync(source, tracker, full=True)
    forget_first_metric()
    assert sync(source, tracker)[run] == rid
    assert _projection(tracker, rid, tmp_path) == expected

    tracker.log_metric(rid, "train.loss", 9.0, timestamp=expected["metrics"][0][2], step=1)
    with pytest.raises(ValueError, match="unexpected metric"):
        sync(source, tracker, full=True)
    assert len(_metrics(tracker, rid)) == 3


def _score(exp, run, split, aggregate, value, *, step, component=None, provisional=False):
    target = {"progress": {"step": step}}
    if component is not None:
        target["component"] = component
    eid, _ = exp.begin_evaluation(run, target, {})
    exp.record_result(run, eid, "observation", {"split": split}, value)
    reference = {"kind": "result", "run_id": run, "evaluation_id": eid, "result_id": "observation"}
    exp.publish_aggregate(run, eid, aggregate, value, {"split": split}, provisional, [reference])
    exp.finish_evaluation(run, eid, "succeeded", complete=True, aggregate_ids=[aggregate])
    return eid


def test_metric_series_are_reversible_and_legacy_projection_can_be_rebuilt(tmp_path, tracker):
    source = Experiment(tmp_path / "store")
    run = _new_run(source)
    cases = [
        ("test", "noisy.loss", 0.25, "eval.test.noisy-2eloss"),
        ("test.noisy", "loss", 0.75, "eval.test-2enoisy.loss"),
        ("test", "noisy-2eloss", 0.5, "eval.test.noisy-2d2eloss"),
        ("", "loss", 0.125, "eval..loss"),
        (None, "loss", 0.375, "eval.-.loss"),
        ("試験", "loss", 0.625, "eval.-e8-a9-a6-e9-a8-93.loss"),
    ]
    for split, name, value, _ in cases:
        _score(source, run, split, name, value, step=1)
    _score(source, run, "test", "noisy.loss", 0.125, step=2)
    _score(source, run, "test", "noisy.loss", 0.875, step=2, component="alternate")
    _score(source, run, "test", "noisy.loss", 0.0, step=2, provisional=True)

    # A version-3 display grouped two canonical series under one key.
    eid = tracker.create_experiment("AutoML", artifact_location=(tmp_path / "old-artifacts").as_uri(), tags={
        "automl.project_id": source.store.project_id,
        "automl.history_head": json.dumps(source.store.tracking_project_head()),
    })
    legacy = tracker.create_run(eid, tags={"automl.run_id": run, "automl.project_id": source.store.project_id})
    tracker.log_metric(legacy.info.run_id, "eval.test.noisy.loss", 0.25, step=1)
    tracker.log_metric(legacy.info.run_id, "eval.test.noisy.loss", 0.75, step=1)
    with pytest.raises(ValueError, match="Unsupported MLflow projection format.*Rebuild"):
        sync(source, tracker, full=True)

    rid = sync(source, tracker, experiment_name="Rebuilt", full=True,
               artifact_location=(tmp_path / "rebuilt-artifacts").as_uri())[run]
    extra = {"eval.test.noisy-2eloss.alternate": 0.875, "provisional.test.noisy-2eloss": 0.0}
    display = {key: value for _, _, value, key in cases} | extra | {"eval.test.noisy-2eloss": 0.125}
    assert tracker.get_run(rid).data.metrics == display
    for split, name, value, key in cases:
        assert decode_metric_key(key) == {"kind": "eval", "split": split, "name": name, "component": None}
        expected = [(1, value), (2, 0.125)] if name == "noisy.loss" else [(1, value)]
        assert sorted((m.step, m.value) for m in tracker.get_metric_history(rid, key)) == expected
    assert decode_metric_key("eval.test.noisy-2eloss.alternate")["component"] == "alternate"
    assert decode_metric_key("provisional.test.noisy-2eloss")["kind"] == "provisional"
    assert len(tracker.get_metric_history(legacy.info.run_id, "eval.test.noisy.loss")) == 2

    receipt = tracker.get_run(rid).data.tags["automl.sync_cursor"]
    _score(source, run, "test", "長" * 40, 1.0, step=3)
    with pytest.raises(ValueError, match="key exceeds 250 characters"):
        sync(source, tracker, experiment_name="Rebuilt")
    assert tracker.get_run(rid).data.tags["automl.sync_cursor"] == receipt
    assert tracker.get_run(rid).data.metrics == display


def test_full_rejects_wrong_display_with_intact_history_and_rebuilds(tmp_path, tracker):
    from mlflow import MlflowClient

    source = Experiment(tmp_path / "store")
    run = _new_run(source)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    points = [(3, 0.75, 1), (3, 0.25, 2), (3, 0.5, 2), (2, 9.0, 3)]
    with source.store.transaction(write=True) as db:
        for step, value, offset in points:
            event = source.store.event(db, run, "training_progress", {"step": step, "loss": value})
            db.execute("UPDATE events SET created_at=? WHERE id=?", ((start + timedelta(milliseconds=offset)).isoformat(), event))
    history = sorted((step, value, 1767225600000 + offset) for step, value, offset in points)
    rid = sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri())[run]
    before = tracker.get_run(rid)
    receipt = before.data.tags["automl.sync_cursor"]
    assert before.data.metrics == {"train.loss": 0.5}
    assert _metrics(tracker, rid) == history

    with sqlite3.connect(tmp_path / "display.db") as db:
        assert db.execute("UPDATE latest_metrics SET value=17 WHERE run_uuid=? AND key='train.loss'", (rid,)).rowcount == 1
    observer = MlflowClient(tracker.tracking_uri)
    assert observer.get_run(rid).data.metrics == {"train.loss": 17.0}
    assert _metrics(observer, rid) == history
    for full in (True, False):
        with pytest.raises(ValueError, match="MLflow latest does not match canonical snapshot.*Rebuild"):
            sync(source, observer, full=full)
        failed = observer.get_run(rid)
        assert failed.data.tags["automl.sync_state"] == "error"
        assert failed.data.tags["automl.sync_cursor"] == receipt
        assert _metrics(observer, rid) == history
        assert observer.get_experiment_by_name("AutoML").tags["automl.full_sync"] == "pending"

    rebuilt_client = MlflowClient(f"sqlite:///{tmp_path}/rebuilt.db")
    rebuilt = sync(source, rebuilt_client, artifact_location=(tmp_path / "rebuilt").as_uri(), full=True)[run]
    assert rebuilt_client.get_run(rebuilt).data.metrics == {"train.loss": 0.5}
    assert _metrics(rebuilt_client, rebuilt) == history


def test_metric_batches_reconcile_partial_batch_in_fresh_client(tmp_path, tracker, monkeypatch):
    from mlflow import MlflowClient

    source = Experiment(tmp_path / "store")
    run = _new_run(source)
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def emit(first, last):
        with source.store.transaction(write=True) as db:
            for step in range(first, last + 1):
                event = source.store.event(db, run, "training_progress", {"step": step, "loss": step / 256})
                date = base_time + timedelta(milliseconds=step)
                db.execute("UPDATE events SET created_at=? WHERE id=?", (date.isoformat(), event))

    emit(1, 1)
    rid = sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri())[run]
    previous = tracker.get_run(rid).data.tags["automl.sync_cursor"]
    emit(2, 151)
    calls = []
    log = tracker.log_batch

    def partial(run_id, *, metrics=(), **kwargs):
        if metrics:
            calls.append(len(metrics))
            if len(calls) == 2:
                log(run_id, metrics=metrics[:11], **kwargs)
                raise OSError("lost response to partial batch")
        log(run_id, metrics=metrics, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(tracker, "log_batch", partial)
        patch.setattr(tracker, "log_metric", lambda *args, **kwargs: pytest.fail("unbatched metric"))
        with pytest.raises(OSError, match="lost response"):
            sync(source, tracker)
    assert calls == [64, 64]
    assert len(_metrics(tracker, rid)) == 1 + 64 + 11
    assert tracker.get_run(rid).data.tags["automl.sync_cursor"] == previous

    fresh = MlflowClient(tracker.tracking_uri)
    sent = []
    log = fresh.log_batch

    def retry(run_id, *, metrics=(), **kwargs):
        sent.extend(metric.step for metric in metrics)
        log(run_id, metrics=metrics, **kwargs)

    monkeypatch.setattr(fresh, "log_batch", retry)
    assert sync(source, fresh)[run] == rid
    assert sent == list(range(77, 152))
    expected = [(step, step / 256, 1767225600000 + step) for step in range(1, 152)]
    assert _metrics(fresh, rid) == expected
    assert fresh.get_run(rid).data.metrics == {"train.loss": 151 / 256}
    assert fresh.get_run(rid).data.tags["automl.sync_cursor"] != previous
    assert sync(source, fresh, full=True)[run] == rid
    assert sent == list(range(77, 152))


def test_incremental_replaces_only_changed_artifacts_and_matches_fresh_full(tmp_path, tracker, monkeypatch):
    from mlflow import MlflowClient

    source = Experiment(tmp_path / "store")
    run = _new_run(source)
    _progress(source, run, 1, 1.0)
    rid = sync(source, tracker, artifact_location=(tmp_path / "artifacts").as_uri())[run]
    uploads = []
    log = tracker.log_dict

    def observe(run_id, data, path):
        uploads.append(path)
        log(run_id, data, path)

    monkeypatch.setattr(tracker, "log_dict", observe)
    fixed = {"plan": ["train"], "components": {"trainer": {
        "implementation": "examples.xor.components.learning.FullBatch",
        "settings": {"rate": 0.1, "precision": {"places": [1, 2]}},
    }}}
    with source.store.transaction(write=True) as db:
        source.store.update_run(db, run, config=fixed)
    assert sync(source, tracker)[run] == rid
    assert uploads == ["automl/config.json"]
    assert _artifact(tracker, rid, "config", tmp_path) == fixed

    eid = _score(source, run, "validation", "loss", 0.25, step=1)
    source.log_evaluation(run, eid, "diagnostic", request_id="d-1", reason="held-out check")
    uploads.clear()
    assert sync(source, tracker)[run] == rid
    assert uploads == ["automl/lineage.json"]
    lineage = _artifact(tracker, rid, "lineage", tmp_path)
    assert lineage["evaluations"][eid]["aggregate_inputs"] == {"loss": [{
        "kind": "result", "run_id": run, "evaluation_id": eid, "result_id": "observation",
    }]}
    diagnostic, = lineage["diagnostics"]
    assert diagnostic["payload"] == {
        "run_id": run, "evaluation_id": eid, "message": "diagnostic", "reason": "held-out check",
    }
    with source.store.transaction(write=True) as db:
        source.store.event(db, run, "non_projected_observation", {"reason": "private"})
    uploads.clear()
    assert sync(source, tracker)[run] == rid
    assert uploads == []

    released = "2100-01-01T00:00:00+00:00"
    with source.store.transaction(write=True) as db:
        source.store.event(db, run, "disaster_recovery", {"reason": "writer isolated", "released_at": released})
        source.store.update_run(db, run, status="interrupted", termination="admin_cut_off",
                                termination_confirmed=False, released_at=released)
    assert sync(source, tracker)[run] == rid
    assert tracker.get_run(rid).info.end_time == 4102444800000
    lineage = _artifact(tracker, rid, "lineage", tmp_path)
    assert lineage["closure"] == {"termination": "admin_cut_off", "termination_confirmed": False,
                                  "released_at": released}
    assert lineage["diagnostics"][-1]["payload"]["reason"] == "writer isolated"

    fresh = MlflowClient(f"sqlite:///{tmp_path}/full.db")
    rebuilt = sync(source, fresh, artifact_location=(tmp_path / "full-artifacts").as_uri(), full=True)[run]
    assert _projection(fresh, rebuilt, tmp_path) == _projection(tracker, rid, tmp_path)
    assert fresh.get_run(rebuilt).data.metrics == tracker.get_run(rid).data.metrics == {
        "train.loss": 1.0, "eval.validation.loss": 0.25,
    }
    expected = [(1, 0.25)]
    for client, target in ((tracker, rid), (fresh, rebuilt)):
        assert [(point.step, point.value) for point in client.get_metric_history(target, "eval.validation.loss")] == expected


def test_sync_reconciles_without_revision_change_and_needs_durable_confirmation(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from automl.experiment import engine

    monkeypatch.chdir(tmp_path)
    exp = Experiment(tmp_path / "store")
    branch = exp.branch()
    with exp.store.transaction(write=True) as db:
        run = exp.store.create_run(db, branch, {"plan": ["train"], "components": {}},
                                   execution_host="unreachable.example")
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/tracking.db")
    rid = sync(exp, client, artifact_location=(tmp_path / "artifacts").as_uri())[run]
    initial = client.get_run(rid)
    assert initial.info.status == "RUNNING"
    assert initial.data.tags["automl.status"] == "accepted"
    assert initial.data.tags["automl.state_confirmed"] == "false"
    before = exp.tracking_revisions()[run]

    # An atomic exit receipt can be read on another host without inspecting its PIDs.
    receipt = exp.root / "runs" / run / "worker.exit"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text("1\n")
    older = Experiment(shutil.copytree(exp.root, tmp_path / "prior" / "store"), existing=True)
    reader = Experiment(exp.root, read_only=True)
    assert reader.status(run)["status"] == "failed"
    sync(reader, client)
    assert client.get_run(rid).data.tags == initial.data.tags
    assert exp.tracking_revisions()[run] == before

    def unavailable(*args):
        raise OSError("source write failed")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_persist", unavailable)
        with pytest.raises(OSError, match="source write failed"):
            sync(exp, client)
    assert exp.store.status(run)["status"] == "accepted"
    assert client.get_run(rid).data.tags == initial.data.tags
    assert client.get_run(rid).info.status == "RUNNING"

    sync(exp, client)
    final = client.get_run(rid)
    assert final.info.status == "FAILED"
    assert final.data.tags["automl.status"] == exp.store.status(run)["status"] == "failed"
    assert final.data.tags["automl.state_confirmed"] == "true"
    assert json.loads(final.data.tags["automl.sync_cursor"])["revision"] == exp.tracking_revisions()[run] > before

    # The backup can observe the same exit. Its independent reconciliation
    # is a different committed history even when it has the same numeric revision.
    with pytest.raises(ValueError, match="stale"):
        sync(older, client)
    assert older.store.status(run)["status"] == "accepted"
    assert older.status(run, reconcile=True)["status"] == "failed"
    assert older.tracking_revisions()[run] == exp.tracking_revisions()[run]
    with pytest.raises(ValueError, match="diverged"):
        sync(older, client, full=True)
    assert client.get_run(rid).data.tags == final.data.tags


def test_cli_requires_existing_supported_store(tmp_path, monkeypatch, capsys):
    import sqlite3

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "store"
    with pytest.raises(SystemExit) as error:
        main([])
    assert error.value.code
    assert "exist" in capsys.readouterr().err.lower()
    assert not root.exists()

    root.mkdir(parents=True)
    history = root / "history.sqlite3"
    with sqlite3.connect(history) as db:
        db.execute("CREATE TABLE another_project(x)")
    original = history.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(["--root", str(root)])
    assert error.value.code
    assert "format" in capsys.readouterr().err.lower()
    assert history.read_bytes() == original
    assert not (root.parent / "work").exists()


if __name__ == "__main__":
    _sync_concurrently(*sys.argv[1:])
