import shutil

import pytest

from automl.experiment import Experiment
from automl.mlflow import main, sync


def test_default_tracker_is_isolated_per_mock_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    monkeypatch.chdir(tmp_path)
    mock = tmp_path / "data" / "mock"
    stores = [Experiment(mock / "store" / case).store for case in ("baseline", "candidate")]
    for store in stores:
        main(["--root", str(store.root)])

    for store in stores:
        work = mock / "work" / store.root.name / "mlflow"
        assert (work / "tracking.db").is_file()
        assert (work / f"{store.project_id}.lock").is_file()
        client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{work}/tracking.db")
        experiment = client.get_experiment_by_name("AutoML")
        assert experiment.tags["automl.project_id"] == store.project_id
        assert experiment.artifact_location == (work / "artifacts").as_uri()
    assert not (mock / "store" / "work").exists()


def test_export_retry_and_projection_rebuild(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    source = Experiment(tmp_path / "store")
    store = source.store
    config = {"plan": ["train"], "components": {"trainer": {
        "implementation": "examples.xor.components.learning.FullBatch", "settings": {"rate": 0.1},
    }}}
    with store.transaction(write=True) as db:
        branch = store.create_branch(db)
        run = store.create_run(db, branch, config)
        store.event(db, run, "training_progress", {"rounds": 10, "loss": 0.25})
        store.finish(db, run, "succeeded")

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/display.db")
    artifacts = (tmp_path / "artifacts").as_uri()
    # The tracker stores the metric but the exporter never receives the response.
    log_metric = client.log_metric
    def disconnect(*args, **kwargs):
        log_metric(*args, **kwargs)
        raise OSError("lost response")

    with monkeypatch.context() as patch:
        patch.setattr(client, "log_metric", disconnect)
        with pytest.raises(OSError, match="lost response"):
            sync(source, client, artifact_location=artifacts)
    experiment = client.get_experiment_by_name("AutoML")
    interrupted, = client.search_runs([experiment.experiment_id])
    assert interrupted.data.tags["automl.sync_state"] == "error"

    mapping = sync(source, client, artifact_location=artifacts)
    assert mapping[run] == interrupted.info.run_id
    assert sync(source, client, artifact_location=artifacts) == mapping
    point, = client.get_metric_history(mapping[run], "train.loss")
    assert (point.step, point.value) == (10, 0.25)
    recorded = client.get_run(mapping[run])
    assert recorded.data.tags["automl.project_id"] == store.project_id
    assert recorded.data.tags["automl.sync_state"] == "synced"
    assert recorded.info.status == "FINISHED"

    copy = tmp_path / "restored" / "store"
    shutil.copytree(store.root, copy)
    restored = Experiment(copy)
    empty_client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/empty.db")
    rebuilt = sync(restored, empty_client, artifact_location=(tmp_path / "rebuilt-artifacts").as_uri())
    assert empty_client.get_run(rebuilt[run]).data.params == recorded.data.params
    point, = empty_client.get_metric_history(rebuilt[run], "train.loss")
    assert (point.step, point.value) == (10, 0.25)


def test_upgrade_synced_rescoring_lineage_without_relogging_metrics(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    mlflow = pytest.importorskip("mlflow")
    exp = Experiment(tmp_path / "store")
    cfg = {"plan": ["evaluate"], "components": {}}
    with exp.store.transaction(write=True) as db:
        producer = exp.store.create_run(db, exp.store.create_branch(db), cfg)
    produced, _ = exp.begin_evaluation(producer, {}, {"versions": {"dataset": "fixed-origin"}})
    exp.log_evaluation(producer, produced, "dataset_opened", component="dataset", version="source")
    with exp.store.transaction(write=True) as db:
        artifact = exp.store.artifacts.save(db, producer, "output", {"pred": b"one"}, details={"evaluation_id": produced})
        run = exp.store.create_run(db, exp.store.create_branch(db), cfg, prediction_artifact=artifact,
                                   prediction_run=producer, versions={"other": "fixed"})
    ids = []
    for version in ("reference-A", "reference-B"):
        eid, _ = exp.begin_evaluation(run, {"prediction_artifact": artifact}, {"versions": {"other": "fixed"}})
        ids.append(eid)
        exp.log_evaluation(run, eid, "dataset_opened", component="dataset", version=version)
        exp.log_evaluation(run, eid, "dataset_split", component="dataset", split="test", version=version)
        exp.finish_evaluation(run, eid, "succeeded", complete=True)
    with exp.store.transaction(write=True) as db:
        exp.store.event(db, run, "training_progress", {"step": 2, "loss": .5})
        exp.store.finish(db, run, "succeeded")
    revisions = exp.tracking_revisions()
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/tracking.db")
    mapping = sync(exp, client, artifact_location=(tmp_path / "artifacts").as_uri())
    rid = mapping[run]
    client.delete_tag(rid, "automl.export_version")
    client.delete_tag(rid, "automl.last_event")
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
    assert client.get_run(rid).data.tags["automl.sync_state"] == "error"
    assert sync(exp, client) == mapping
    lineage = json.loads(Path(client.download_artifacts(rid, "automl/lineage.json")).read_text())
    assert lineage["prediction_origin"]["evaluation_id"] == produced
    assert lineage["prediction_origin"]["events"][-1]["payload"]["version"] == "source"
    for eid, version in zip(ids, ("reference-A", "reference-B"), strict=True):
        entry = lineage["evaluations"][eid]
        assert entry["fixed_versions"] == {"other": "fixed"}
        assert entry["opened_versions"] == {"dataset": version}
        assert entry["dataset_events"][1]["split"] == "test"
    assert len(client.get_metric_history(rid, "train.loss")) == 1
    assert exp.tracking_revisions() == revisions
