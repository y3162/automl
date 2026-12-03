import hashlib
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import yaml

from automl.experiment import Components, Experiment, ExperimentError, replay
from automl.transform import Identity
from examples.xor.components.catalog import json_bytes
from examples.xor.components.data import CsvDataset, InlineDataset, ScaleFeatures


FIXTURE = Path(__file__).resolve().parents[3] / "src/examples/xor/samples.csv"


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
    assert status["status"] == "succeeded", status["stage_reasons"]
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
    stage, = recipe["stages"]
    assert stage == {"component": {"name": "transform", "implementation": "examples.xor.components.data.ScaleFeatures",
                                   "settings": {"scale": 2}, "source_id": status["source_id"],
                                   "reproduction_schema": None},
                     "input": {"dataset_version": version, "sample_id": "train/0"},
                     "applied": True, "reproduction": {"scale": 2}}
    assert recipe["batched"] and recipe["expected_sha256"] == hashlib.sha256(
        json_bytes(catalog.get_generated(used)["content"]),
    ).hexdigest()
    original = catalog.open_version(version).get_sample("train/0")
    replayed = ScaleFeatures(2).apply([original.data], reproduction=stage["reproduction"])
    assert catalog.verify_generated(used, replayed.data)
    assert [(row["sample_id"], row["position"], row["applied_value"]) for row in experiment.search_training_usage(
        run, condition="scale", minimum=2, maximum=2,
    )] == [(used, 1, 2)]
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
    expected = frozen.get_sample("104")
    assert expected.metadata["label"] == 1
    assert second.open_version(b).get_sample("104").metadata["label"] == 0

    restored = tmp_path / "two/data/mock/store/test"
    shutil.copytree(store, restored)
    store.rename(store.with_name("offline"))
    csv.unlink()
    monkeypatch.setenv("AUTOML_STORE", str(restored))
    CsvDataset.verify_version({}, source, a)
    assert not (tmp_path / "two/data/mock/work").exists()
    replica = CsvDataset.build({"path": "xor.csv", "sha256": a}, root=source)
    assert replica.create_version("stable") == a
    assert list(replica.open_version(b).iter_samples(split="test"))[1].sample_id == "105"
    assert list(replica.open_version(a).iter_samples(split="test"))[0] == expected


def test_csv_version_reopens_with_the_same_ids_splits_and_values(tmp_path, monkeypatch):
    mock = tmp_path / "data/mock"
    monkeypatch.setenv("AUTOML_STORE", str(mock / "store"))
    csv = tmp_path / "xor.csv"
    csv.write_bytes(
        b"sample_id,x1,x2,label\r\n128,-1.250,2.0,1\n105,.001,-4,0\r\n"
        b"80,-1,0.0,0\n104,123.5,-0.03125,1\n0,1,1,0"
    )
    dataset = CsvDataset.build({"path": csv.name}, root=tmp_path)
    version_id = dataset.create_version("first")
    work = mock / "work"
    existing = set(work.rglob("*"))
    expected = {
        "train": [("128", (-1.25, 2), 1), ("0", (1, 1), 0)],
        "validation": [("80", (-1, 0), 0)],
        "test": [("105", (0.001, -4), 0), ("104", (123.5, -0.03125), 1)],
    }

    def check_version():
        version = dataset.open_version(version_id)
        for split, rows in expected.items():
            assert [(s.sample_id, s.data, s.metadata["label"]) for s in version.iter_samples(split=split)] == rows
            for sample_id, data, label in rows:
                sample = version.get_sample(sample_id)
                assert (sample.sample_id, sample.data, sample.metadata["label"]) == (sample_id, data, label)
        with pytest.raises(KeyError):
            version.get_sample("999")

    check_version()
    csv.unlink()
    check_version()
    assert set(work.rglob("*")) == existing


def test_csv_iteration_reads_verified_bytes_and_new_reads_detect_corruption(tmp_path, monkeypatch):
    store = tmp_path / "data/mock/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    csv = tmp_path / "xor.csv"
    original = b"sample_id,x1,x2,label\n104,1,-1,1\n105,-1.25,-2,0\n"
    csv.write_bytes(original)
    settings = {"path": csv.name}
    dataset = CsvDataset.build(settings, root=tmp_path)
    version_id = dataset.create_version("first")
    version = dataset.open_version(version_id)

    samples = version.iter_samples(split="test")
    assert next(samples).sample_id == "104"
    retained = store / "inputs" / version_id
    corrupt = original.replace(b"-1.25,-2,0", b"10.25,-2,1")
    retained.write_bytes(corrupt)
    last, = samples
    assert (last.sample_id, last.data, last.metadata["label"]) == ("105", (-1.25, -2), 0)

    with pytest.raises(ValueError, match="checksum"):
        version.get_sample("105")
    with pytest.raises(ValueError, match="checksum"):
        list(version.iter_samples(split="test"))
    with pytest.raises(ValueError, match="checksum"):
        dataset.open_version(version_id)
    with pytest.raises(ValueError, match="checksum"):
        CsvDataset.verify_version(settings, tmp_path, version_id)
    assert retained.read_bytes() == corrupt
    assert csv.read_bytes() == original


def test_reevaluating_an_xor_checkpoint_with_a_corrected_csv_label(workspace):
    root, source = workspace
    csv = source / "xor.csv"
    rows = b"sample_id,x1,x2,label\n0,1,1,0\n80,-1,1,1\n"
    csv.write_bytes(rows + b"104,1,-1,1\n")
    first_version = hashlib.sha256(csv.read_bytes()).hexdigest()
    (source / "train.yaml").write_text(yaml.safe_dump({
        "extends": "tests/examples/xor/legacy/full_batch.yaml", "components": {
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


def _resolved_scale_stage(root, version, sample_id, data):
    source_id = replay.capture_source(root / "data/mock/store", root)
    components = Components({"components": {"scale": {
        "implementation": "examples.xor.components.data.ScaleFeatures", "settings": {"scale": 2},
    }}}, root, source_id=source_id)
    transform = components.create("scale", ScaleFeatures)
    return transform.apply_stage(data, input={"dataset_version": version, "sample_id": sample_id})


def test_generated_registration_retry_provenance_and_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/mock/store"))
    dataset = InlineDataset.build({"splits": {"train": [[1, -1, 1]], "test": []}}, root=tmp_path)
    version = dataset.create_version("data")
    sample = dataset.open_version(version).get_sample("train/0")
    result, stage = _resolved_scale_stage(tmp_path, version, sample.sample_id, sample.data)
    content = result.tolist()
    recipe = {
        "stages": [stage],
        "expected_sha256": hashlib.sha256(json_bytes(content)).hexdigest(),
    }
    standalone = ScaleFeatures(2)
    _, unknown = standalone.apply_stage(sample.data, input=stage["input"])
    assert unknown["component"] is None
    with pytest.raises(ValueError, match="Unknown Transform component reference"):
        dataset.register_generated("unknown", recipe={**recipe, "stages": [unknown]})
    without_digest = {k: v for k, v in recipe.items() if k != "expected_sha256"}
    with pytest.raises(ValueError, match="expected_sha256"):
        dataset.register_generated("derived", recipe=without_digest)
    assert dataset.registration_status("derived")["status"] == "failed"
    with pytest.raises(ValueError, match="SHA-256"):
        dataset.register_generated("derived", recipe={**recipe, "expected_sha256": "unknown"})
    with pytest.raises(ValueError, match="differs"):
        dataset.register_generated("pair", recipe=recipe, content=[0, 0])
    with pytest.raises(ValueError, match="differs"):
        dataset.register_generated("pair", recipe=without_digest, content=[0, 0])
    wrong_but_addressed = {**recipe, "expected_sha256": hashlib.sha256(json_bytes([0, 0])).hexdigest()}
    with pytest.raises(ValueError, match="differs from the XOR recipe"):
        dataset.register_generated("pair", recipe=wrong_but_addressed, content=[0, 0])
    paired = dataset.register_generated("pair", recipe=without_digest, content=result)
    assert dataset.ensure_recipe(paired) == without_digest
    assert dataset.verify_generated(paired, content)
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: dataset.register_generated("derived", recipe=recipe), range(4)))
    assert len(set(ids)) == 1
    sample_id = ids[0]
    assert dataset.registration_status("derived") == {"status": "succeeded", "sample_id": sample_id}
    saved = dataset.get_generated(sample_id)
    assert saved["content"] is None
    assert saved["recipe"] == recipe
    restored = standalone.apply(sample.data, reproduction=saved["recipe"]["stages"][0]["reproduction"])
    assert dataset.verify_generated(sample_id, restored.data)
    assert not dataset.verify_generated(sample_id, [0, 0])
    with pytest.raises(ValueError, match="different"):
        dataset.register_generated("derived", content=[0, 0])
    missing_stage = {**stage, "input": {**stage["input"], "sample_id": "train/42"}}
    with pytest.raises(ValueError, match="unavailable"):
        dataset.register_generated("missing", recipe={**recipe, "stages": [missing_stage]})
    assert dataset.registration_status("missing")["status"] == "failed"

    bare_id = dataset.register_generated("bare", content=result)
    assert dataset.verify_generated(bare_id, content)
    assert not dataset.verify_generated(bare_id, [0, 0])
    with pytest.raises(ValueError, match="recipe"):
        dataset.ensure_recipe(bare_id)
    dataset.ensure_recipe(bare_id, recipe=recipe)
    assert dataset.register_generated("bare", content=content) == bare_id
    with pytest.raises(ValueError, match="different recipe"):
        dataset.ensure_recipe(bare_id, recipe={**recipe, "stages": [{**stage, "reproduction": {"scale": 3}}]})
    assert dataset.get_generated(bare_id) == {"recipe": recipe, "content": content}
    InlineDataset.verify_version({}, tmp_path, version)
    with sqlite3.connect(dataset.catalog) as db:
        db.execute("UPDATE versions SET splits=? WHERE id=?", (b"{}", version))
    with pytest.raises(ValueError, match="checksum"):
        InlineDataset.verify_version({}, tmp_path, version)
    with pytest.raises(ValueError, match="checksum"):
        dataset.open_version(version)


def test_xor_registration_can_retry_after_its_input_version_becomes_available(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STORE", str(tmp_path / "data/mock/store"))
    csv = tmp_path / "xor.csv"
    csv.write_bytes(b"sample_id,x1,x2,label\n0,1,1,0\n")
    dataset = CsvDataset.build({"path": csv.name}, root=tmp_path)
    revised = csv.read_bytes() + b"104,1,-1,1\n"
    version = hashlib.sha256(revised).hexdigest()
    expected, stage = _resolved_scale_stage(tmp_path, version, "104", [1, -1])
    recipe = {"stages": [stage], "expected_sha256": hashlib.sha256(json_bytes(expected)).hexdigest()}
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
    assert dataset.verify_generated(sample_id, [2.0, -2.0])


def test_global_verification_audits_unused_catalogs_without_external_inputs(tmp_path, monkeypatch):
    root = tmp_path / "data/mock/store"
    exp = Experiment(root, source=tmp_path)
    exp.branch()
    monkeypatch.setenv("AUTOML_STORE", str(root))
    csv = tmp_path / "xor.csv"
    shutil.copyfile(FIXTURE, csv)
    dataset = CsvDataset.build({"path": "xor.csv"}, root=tmp_path)
    version = dataset.create_version("no-run")
    csv.unlink()
    inline = InlineDataset.build({"splits": {"train": [[1, 0, 1]]}}, root=tmp_path)
    inline_version = inline.create_version("inline-v1")
    inline.register_generated("derived", recipe={"input": [inline_version, "train/0"],
                              "expected_sha256": hashlib.sha256(json_bytes([1])).hexdigest()}, content=[1])
    assert exp.verify()["issues"] == []
    with sqlite3.connect(inline.catalog) as db:
        db.execute("UPDATE generated SET recipe=?", (b'{"input":["missing","train/0"]}',))
    (root / "inputs" / version).unlink()
    issues = exp.verify()["issues"]
    assert {i["path"] for i in issues} == {"datasets/xor/inline.sqlite3", "datasets/xor/csv.sqlite3"}
    inline.catalog.unlink()
    with pytest.raises(ValueError, match="Missing registered dataset catalog"):
        inline.create_version("another-request")
    assert any(i["path"] == "datasets/xor/inline.sqlite3" for i in exp.verify()["issues"])
    assert not inline.catalog.exists()


def test_global_verification_checks_a_generated_transform_source(tmp_path, monkeypatch):
    root = tmp_path / "data/mock/store"
    monkeypatch.setenv("AUTOML_STORE", str(root))
    experiment = Experiment(root, source=tmp_path)
    experiment.branch()
    dataset = InlineDataset.build({"splits": {"train": [[1, -1, 1]]}}, root=tmp_path)
    version = dataset.create_version("fixed")
    # The stage has its own archive, independent of the reader bound at creation.
    (tmp_path / "source_marker.py").write_text("marker = True\n")
    result, stage = _resolved_scale_stage(tmp_path, version, "train/0", [1, -1])
    recipe = {"stages": [stage], "expected_sha256": hashlib.sha256(json_bytes(result)).hexdigest()}
    dataset.register_generated("transformed", recipe=recipe)
    assert experiment.verify()["ready"]
    source_id = stage["component"]["source_id"]
    (root / "sources" / (source_id + ".zip")).unlink()
    issue, = experiment.verify()["issues"]
    assert issue["path"] == "datasets/xor/inline.sqlite3"
    assert "transformed" in issue["reason"] and source_id in issue["reason"]


def test_preexisting_recipe_without_comparison_is_unusable(tmp_path, monkeypatch):
    root = tmp_path / "data/mock/store"
    monkeypatch.setenv("AUTOML_STORE", str(root))
    exp = Experiment(root, source=tmp_path)
    exp.branch()
    dataset = InlineDataset.build({"splits": {"dev": [[1, 1, 0]]}}, root=tmp_path)
    version = dataset.create_version("holdout")
    fixed = dataset.open_version(version)
    assert [s.sample_id for s in fixed.iter_samples(split="dev")] == ["dev/0"]
    with pytest.raises(ValueError, match="unknown XOR split"):
        list(fixed.iter_samples(split="validation"))
    recipe = {"input": [version, "dev/0"], "transform": "automl.transform.Identity",
              "transform_version": "1", "conditions": {}}
    expected = hashlib.sha256(json_bytes([1, 1])).hexdigest()
    with pytest.raises(ValueError, match="require stages from a resolved component"):
        dataset.register_generated("bad", recipe={**recipe, "expected_sha256": expected})
    uid = dataset.register_generated("bad", content=[1, 1])
    # Simulate a malformed success whose internal digest consistently describes the bad record.
    payload = json_bytes({"recipe": recipe, "content": None})
    with sqlite3.connect(dataset.catalog) as db:
        db.execute("UPDATE generated SET registration=?,recipe=? WHERE id=?", (payload, json_bytes(recipe), uid))
        dataset._record_registration(db, "bad", uid, payload, json_bytes(recipe))
        db.execute("UPDATE generated_attempts SET payload_sha256=? WHERE request=?",
                   (hashlib.sha256(payload).hexdigest(), "bad"))
    assert dataset.get_generated(uid) == {"recipe": recipe, "content": None}
    for read in (lambda: dataset.ensure_recipe(uid), lambda: dataset.verify_generated(uid, [1, 1])):
        with pytest.raises(ValueError, match="no comparison reference"):
            read()
    audit = exp.verify()
    assert not audit["ready"] and any("no comparison reference" in item["reason"] for item in audit["issues"])


def test_shared_csv_input_needs_explicit_registration(tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    version = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    inputs = store / "inputs"
    inputs.mkdir(parents=True)
    shutil.copyfile(FIXTURE, inputs / version)
    spec = {"path": "absent.csv", "sha256": version}
    ds = CsvDataset.build(spec, root=tmp_path)
    for read in (lambda: ds.open_version(version), lambda: CsvDataset.verify_version(spec, tmp_path, version)):
        with pytest.raises(KeyError, match="Unregistered"):
            read()
    assert not ds.catalog.exists()
    assert ds.create_version("first") == version
    opened = ds.open_version(version)
    assert opened.get_sample("0").sample_id == "0"
    retained = inputs / version
    original = retained.read_bytes()
    header, first, rest = original.split(b"\n", 2)
    fields = first.split(b",")
    fields[-1] = b"1" if fields[-1] == b"0" else b"0"
    retained.write_bytes(b"\n".join((header, b",".join(fields), rest)))
    with pytest.raises(ValueError, match="checksum"):
        opened.get_sample("0")
    retained.unlink()
    shutil.copyfile(FIXTURE, tmp_path / "absent.csv")
    for read in (lambda: ds.open_version(version), lambda: CsvDataset.verify_version(spec, tmp_path, version)):
        with pytest.raises(FileNotFoundError):
            read()
    assert not (inputs / version).exists()
