import hashlib
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import yaml

from automl.experiment import Experiment, ExperimentError
from automl.transform import Identity
from examples.xor.components.catalog import json_bytes
from examples.xor.components.data import CsvDataset, InlineDataset, ScaleFeatures


FIXTURE = Path(__file__).resolve().parents[3] / "configs/examples/xor/samples.csv"


def test_reapply_xor_transforms_to_unlabeled_features():
    inputs = np.array([[1, -1]])
    identity = Identity()
    unchanged = identity.apply(inputs)
    assert unchanged.reproduction == {}
    np.testing.assert_array_equal(unchanged.data, [[1, -1]])
    np.testing.assert_array_equal(identity.apply(inputs, reproduction=unchanged.reproduction).data, inputs)
    with pytest.raises(ValueError, match="reproduction"):
        identity.apply(inputs, reproduction={"scale": 2})

    scale = ScaleFeatures(2)
    scaled = scale.apply(unchanged.data)
    assert scaled.reproduction == {"scale": 2}
    np.testing.assert_array_equal(scaled.data, [[2, -2]])
    np.testing.assert_array_equal(scale.apply(inputs, reproduction=scaled.reproduction).data, scaled.data)
    with pytest.raises(ValueError, match="scale"):
        scale.apply(inputs, reproduction={"scale": 3})


def test_unbatched_xor_usage_distinguishes_repeats_retries_and_prefetch(worker_workspace, monkeypatch):
    root, source = worker_workspace
    (source / "unbatched.yaml").write_text(yaml.safe_dump({
        "extends": "fast.yaml", "plan": ["train"], "components": {
            "trainer": {"implementation": "worker_cases.UnbatchedXor"},
            "transform": {"implementation": "examples.xor.components.data.ScaleFeatures", "settings": {"scale": 2}},
        },
    }))
    experiment = Experiment(root, source=source)
    branch = experiment.branch()
    run = experiment.start(branch, "unbatched.yaml")
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "succeeded", status
    monkeypatch.setenv("AUTOML_STORE", str(root))
    catalog = InlineDataset.build(status["config"]["components"]["dataset"]["settings"], root=source)
    registrations = [catalog.registration_status(key) for key in ("train/0", "train/1")]
    assert all(r["status"] == "succeeded" for r in registrations)
    used, prefetched = [r["sample_id"] for r in registrations]
    assert used != prefetched
    history = experiment.training_usage(run)
    assert history["batches"] == []
    assert [(r["position"], r["sample_ids"], r["batch_id"], r["committed"]) for r in history["records"]] == [
        (1, [used], None, True), (2, [used], None, False),
    ]
    checkpoint, = (a for a in experiment.history(run)["artifacts"] if a["kind"] == "checkpoint")
    committed = experiment.training_usage(run, checkpoint=checkpoint["id"])
    assert committed["records"] == history["records"][:1] and committed["committed_samples"] == 1
    recipe = catalog.get_generated(used)["recipe"]
    version = status["dataset_versions"]["dataset"]
    assert recipe == {"input": [version, "train/0"], "transform": "examples.xor.components.data.ScaleFeatures",
                      "transform_version": "1", "conditions": {"scale": 2}}
    original = catalog.open_version(version).get_sample("train/0")
    replayed = ScaleFeatures(2).apply([original.data], reproduction=recipe["conditions"])
    assert catalog.verify_generated(used, replayed.data)
    with pytest.raises(ExperimentError, match="does not support resum"):
        experiment.resume(branch)
    assert [r["id"] for r in experiment.history()["runs"]] == [run]


def test_fixed_xor_splits_are_balanced_and_disjoint(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/mock/store"))
    shutil.copyfile(FIXTURE, tmp_path / "xor.csv")
    dataset = CsvDataset.build({"path": "xor.csv"}, root=tmp_path)
    version = dataset.open_version(dataset.create_version("first"))
    ids = set()
    for split, count in (("train", 320), ("validation", 96), ("test", 96)):
        rows = list(version.iter_samples(split=split))
        assert len(rows) == count
        assert sum(row.metadata["label"] for row in rows) == count // 2
        for row in rows:
            assert row.sample_id not in ids
            ids.add(row.sample_id)
            x, y = row.data
            assert row.metadata["label"] == ((x > 0) != (y > 0))
    assert next(version.iter_samples(split="test")).sample_id == "104"


def test_csv_version_reuse_and_backup_preserve_the_original_labels(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    csv = source / "xor.csv"
    header = "sample_id,x1,x2,label\n"
    csv.write_text(header + "0,1,1,0\n104,1,-1,1\n")
    store = tmp_path / "one/data/mock/store/test"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    first = CsvDataset.build({"path": "xor.csv"}, root=source)
    a = first.create_version("stable")
    frozen = first.open_version(a)
    csv.write_text(header + "104,1,-1,0\n105,-1,1,1\n")
    second = CsvDataset.build({"path": "xor.csv", "sha256": None}, root=source)
    assert second.create_version("stable") == a
    b = second.create_version("new-selection")
    assert b != a
    assert frozen.get_sample("104").metadata["label"] == 1
    assert second.open_version(b).get_sample("104").metadata["label"] == 0

    restored = tmp_path / "two/data/mock/store/test"
    shutil.copytree(store, restored)
    monkeypatch.setenv("AUTOML_STORE", str(restored))
    csv.unlink()
    CsvDataset.verify_version({}, source, a)
    assert not (tmp_path / "two/data/mock/work").exists()
    replica = CsvDataset.build({"path": "xor.csv", "sha256": a}, root=source)
    assert replica.create_version("stable") == a
    assert list(replica.open_version(b).iter_samples(split="test"))[1].sample_id == "105"
    assert list(replica.open_version(a).iter_samples(split="test"))[0] == frozen.get_sample("104")


@pytest.mark.parametrize(("column", "wrong_value"), [("id", "105"), ("split", "train"), ("offset", 0)])
def test_opening_a_csv_version_repairs_each_kind_of_index_mismatch(tmp_path, monkeypatch, column, wrong_value):
    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/mock/store"))
    (tmp_path / "xor.csv").write_text("sample_id,x1,x2,label\n0,1,1,0\n80,-1,1,1\n104,1,-1,1\n")
    dataset = CsvDataset.build({"path": "xor.csv"}, root=tmp_path)
    version = dataset.create_version("first")
    index = dataset.open_version(version).catalog
    with sqlite3.connect(index) as db:
        db.execute(f"UPDATE samples SET {column}=? WHERE version=? AND id='104'", (wrong_value, version))

    repaired = dataset.open_version(version)
    for split, sample_id, features, label in (
        ("train", "0", (1, 1), 0), ("validation", "80", (-1, 1), 1), ("test", "104", (1, -1), 1),
    ):
        row, = repaired.iter_samples(split=split)
        assert (row.sample_id, row.data, row.metadata["label"]) == (sample_id, features, label)
        assert repaired.get_sample(sample_id) == row
    with pytest.raises(KeyError):
        repaired.get_sample("105")


def test_reevaluating_an_xor_checkpoint_with_a_corrected_csv_label(workspace):
    root, source = workspace
    csv = source / "xor.csv"
    rows = b"sample_id,x1,x2,label\n0,1,1,0\n80,-1,1,1\n"
    csv.write_bytes(rows + b"104,1,-1,1\n")
    first_version = hashlib.sha256(csv.read_bytes()).hexdigest()
    (source / "train.yaml").write_text(yaml.safe_dump({
        "extends": "configs/examples/xor/full_batch.yaml", "components": {
            "dataset": {"settings": {"path": csv.name}},
            "trainer": {"settings": {"rounds": 1}},
        },
    }))
    experiment = Experiment(root, source=source)
    branch = experiment.branch()
    trained = experiment.start(branch, "train.yaml")

    def read_test_prediction(run):
        status = experiment.wait(run, timeout=60)
        assert status["status"] == "succeeded", status
        evaluation, = (e for e in experiment.list_evaluations(run, limit=3)["evaluations"]
                       if e["conditions"]["split"] == "test")
        row = experiment.get_result(run, evaluation["evaluation_id"], "104")
        assert row["target"]["dataset_version"] == status["dataset_versions"]["dataset"]
        return evaluation["target"]["checkpoint_id"], row["target"]["dataset_version"], row["value"]

    checkpoint, version, original = read_test_prediction(trained)
    assert version == first_version and original["label"] == 1
    csv.write_bytes(rows + b"104,1,-1,0\n")
    revised_version = hashlib.sha256(csv.read_bytes()).hexdigest()
    inherited = experiment.start(branch, evaluate=checkpoint)
    assert read_test_prediction(inherited) == (checkpoint, first_version, original)

    def score_csv(digest):
        (source / "corrected.yaml").write_text(yaml.safe_dump({"components": {
            "dataset": {"settings": {"path": csv.name, "sha256": digest}},
        }}))
        corrected = experiment.start(branch, "corrected.yaml", evaluate=checkpoint)
        return read_test_prediction(corrected)

    selected, version, measured = score_csv(None)
    assert (selected, version, measured["label"]) == (checkpoint, revised_version, 0)
    assert measured["prediction"] == original["prediction"]
    assert measured["correct"] != original["correct"]
    csv.unlink()
    assert score_csv(revised_version) == (checkpoint, revised_version, measured)
    assert read_test_prediction(trained) == (checkpoint, first_version, original)


def test_csv_validation_before_version_creation(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/mock/store"))
    csv = tmp_path / "invalid.csv"
    csv.write_text("sample_id,x1,x2,label\n1,1,-1,1\n1,-1,1,1\n")
    with pytest.raises(ValueError, match="duplicate"):
        CsvDataset.resolve_settings({"path": "invalid.csv"}, root=tmp_path)
    csv.write_text("sample_id,x1,x2,label\n1,nan,-1,1\n")
    with pytest.raises(ValueError, match="finite"):
        CsvDataset.resolve_settings({"path": "invalid.csv"}, root=tmp_path)
    assert not (tmp_path / "data/mock/store").exists()


def test_generated_registration_retry_provenance_and_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/mock/store"))
    dataset = InlineDataset.build({"splits": {"train": [[1, -1, 1]], "test": []}}, root=tmp_path)
    version = dataset.create_version("data")
    sample = dataset.open_version(version).get_sample("train/0")
    transform = ScaleFeatures(2.0)
    result = transform.apply(sample.data)
    content = result.data.tolist()
    recipe = {
        "input": [version, sample.sample_id],
        "transform": "examples.xor.components.data.ScaleFeatures",
        "transform_version": "1",
        "conditions": result.reproduction,
        "expected_sha256": hashlib.sha256(json_bytes(content)).hexdigest(),
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: dataset.register_generated("derived", recipe=recipe), range(4)))
    assert len(set(ids)) == 1
    sample_id = ids[0]
    assert dataset.registration_status("derived") == {"status": "succeeded", "sample_id": sample_id}
    saved = dataset.get_generated(sample_id)
    assert saved["content"] is None
    assert saved["recipe"] == recipe
    restored = transform.apply(sample.data, reproduction=saved["recipe"]["conditions"])
    assert dataset.verify_generated(sample_id, restored.data)
    assert not dataset.verify_generated(sample_id, [0, 0])
    with pytest.raises(ValueError, match="different"):
        dataset.register_generated("derived", content=[0, 0])
    with pytest.raises(ValueError, match="unavailable"):
        dataset.register_generated("missing", recipe={**recipe, "input": [version, "train/42"]})
    assert dataset.registration_status("missing")["status"] == "failed"

    bare_id = dataset.register_generated("bare", content=result.data)
    assert dataset.verify_generated(bare_id, content)
    assert not dataset.verify_generated(bare_id, [0, 0])
    with pytest.raises(ValueError, match="recipe"):
        dataset.ensure_recipe(bare_id)
    dataset.ensure_recipe(bare_id, recipe=recipe)
    assert dataset.register_generated("bare", content=content) == bare_id
    with pytest.raises(ValueError, match="different recipe"):
        dataset.ensure_recipe(bare_id, recipe={**recipe, "conditions": {"scale": 3}})
    assert dataset.get_generated(bare_id) == {"recipe": recipe, "content": content}
    InlineDataset.verify_version({}, tmp_path, version)
    with sqlite3.connect(dataset.catalog) as db:
        db.execute("UPDATE versions SET splits=? WHERE id=?", (b"{}", version))
    with pytest.raises(ValueError, match="checksum"):
        InlineDataset.verify_version({}, tmp_path, version)


def test_xor_registration_can_retry_after_its_input_version_becomes_available(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/mock/store"))
    csv = tmp_path / "xor.csv"
    csv.write_bytes(b"sample_id,x1,x2,label\n0,1,1,0\n")
    dataset = CsvDataset.build({"path": csv.name}, root=tmp_path)
    revised = csv.read_bytes() + b"104,1,-1,1\n"
    version = hashlib.sha256(revised).hexdigest()
    recipe = {"input": [version, "104"], "transform": "examples.xor.components.data.ScaleFeatures",
              "transform_version": "1", "conditions": {"scale": 2}}
    assert dataset.registration_status("derived") == {"status": "unknown"}
    validating, release = Event(), Event()
    open_version = dataset.open_version

    def wait_before_open(version_id):
        validating.set()
        assert release.wait(10)
        return open_version(version_id)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(dataset, "open_version", wait_before_open)
        registration = pool.submit(dataset.register_generated, "derived", recipe=recipe)
        try:
            assert validating.wait(10)
            assert dataset.registration_status("derived") == {"status": "pending"}
        finally:
            release.set()
        with pytest.raises(ValueError, match="input unavailable") as failure:
            registration.result(timeout=10)
    assert dataset.registration_status("derived") == {"status": "failed", "reason": str(failure.value)}

    csv.write_bytes(revised)
    updated = CsvDataset.build({"path": csv.name}, root=tmp_path)
    assert updated.create_version("revised") == version
    sample_id = dataset.register_generated("derived", recipe=recipe)
    assert dataset.register_generated("derived", recipe=recipe) == sample_id
    assert dataset.registration_status("derived") == {"status": "succeeded", "sample_id": sample_id}
    assert dataset.get_generated(sample_id) == {"recipe": recipe, "content": None}
    with pytest.raises(ValueError, match="no comparison reference"):
        dataset.verify_generated(sample_id, [2, -2])


def test_global_verification_audits_unused_catalogs_without_external_inputs(tmp_path, monkeypatch):
    from automl.experiment import Experiment

    root = tmp_path / "data/mock/store"
    exp = Experiment(root, source=tmp_path)
    monkeypatch.setenv("AUTOML_STORE", str(root))
    csv = tmp_path / "xor.csv"
    shutil.copyfile(FIXTURE, csv)
    dataset = CsvDataset.build({"path": "xor.csv"}, root=tmp_path)
    version = dataset.create_version("no-run")
    csv.unlink()
    inline = InlineDataset.build({"splits": {"train": [[1, 0, 1]]}}, root=tmp_path)
    inline.register_generated("derived", recipe={"input": [inline.version, "train/0"]}, content=[1])
    assert exp.verify()["issues"] == []
    with sqlite3.connect(inline.catalog) as db:
        db.execute("UPDATE generated SET recipe=?", (b'{"input":["missing","train/0"]}',))
    (root / "inputs" / version).unlink()
    issues = exp.verify()["issues"]
    assert {i["path"] for i in issues} == {"datasets/xor/inline.sqlite3", "datasets/xor/csv.sqlite3"}
    inline.catalog.unlink()
    assert any(i["path"] == "datasets/xor/inline.sqlite3" for i in exp.verify()["issues"])
    assert not inline.catalog.exists()
