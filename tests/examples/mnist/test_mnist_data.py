import hashlib
import json
import os
import shlex
import shutil
import sqlite3
import struct
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from automl.experiment import Experiment
from examples.mnist.data import MnistDataset
from examples.mnist.prepare import CORPUS_PATH, DEPLOYMENT, IDX_ENV, corpus_files, deployed_files, setup_data


def copy_files(project, directory):
    copies = {}
    for role, source in deployed_files(project).items():
        target = directory / role / f"relocated {source.name}"
        target.parent.mkdir(parents=True)
        copies[role] = Path(shutil.copyfile(source, target))
    return copies


def test_make_setup_data_redeploys_individual_files_with_the_same_identity(mnist_project, tmp_path):
    repo = Path(__file__).resolve().parents[3]
    shutil.copy(repo / "Makefile", mnist_project)
    (mnist_project / "scripts").mkdir()
    shutil.copy(repo / "scripts/setup_data.py", mnist_project / "scripts")
    relocated = copy_files(mnist_project, tmp_path / "relocated corpus")
    (mnist_project / ".env").write_text("\n".join(
        f"{key}={shlex.quote(str(relocated[role]))}" for role, key in IDX_ENV.items()) + "\n")
    settings = {"validation_size": 4}
    initial = MnistDataset.build(settings, root=mnist_project)
    first_id = initial.create_version("original IDX")
    link = mnist_project / CORPUS_PATH
    original = link.resolve(strict=True)
    # Keep a stale legacy WAL open while switching the deployment. The normal
    # reader must obtain labels and pixels from the explicitly configured IDX.
    legacy = mnist_project / DEPLOYMENT.with_name("metadata.sqlite3")
    with closing(sqlite3.connect(legacy)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("CREATE TABLE samples (partition TEXT, idx INTEGER, label INTEGER)")
        db.execute("INSERT INTO samples VALUES ('test', 0, 9)")
        db.commit()
        assert legacy.with_name(legacy.name + "-wal").is_file()
        subprocess.run(["make", "setup-data", "CORPUS=mnist", f"VENV_PYTHON={sys.executable}"],
                       cwd=mnist_project, check=True,
                       env={**os.environ, "PYTHONPATH": str(repo / "src")})
        assert deployed_files(mnist_project) == relocated
        assert {role: path.resolve(strict=True) for role, path in corpus_files(link).items()} == relocated
        assert original != link.resolve(strict=True)
        assert all(path.is_file() for path in corpus_files(original).values())
        assert db.execute("SELECT label FROM samples").fetchone() == (9,)
        rebuilt = MnistDataset.build(settings, root=mnist_project)
        assert rebuilt.create_version("rebuilt IDX") == first_id
        MnistDataset.verify_version(settings, mnist_project, first_id)
        version = rebuilt.open_version(first_id)
        try:
            sample = version.get_sample("train/23")
            assert sample.metadata == {"label": 3}
            np.testing.assert_array_equal(sample.data, np.full((1, 28, 28), 75 / 255, dtype=np.float32))
            assert version.get_sample("test/0").metadata == {"label": 0}
        finally:
            version.close()
    assert MnistDataset.resolve_settings(settings, mnist_project) == {
        "validation_size": 4,
        "idx_files": {
            role: {"count": 24 if role.startswith("train_") else 8,
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for role, path in relocated.items()
        },
    }


@pytest.mark.parametrize(("role", "offset", "value", "message"), [
    ("train_images", 2, None, "Truncated.*header"),
    ("train_images", 0, struct.pack(">I", 2049), "magic number"),
    ("train_images", 8, struct.pack(">I", 29), "dimensions"),
    ("train_images", 16, None, "image file size"),
    ("train_labels", 0, struct.pack(">I", 2051), "magic number"),
    ("train_labels", 4, struct.pack(">I", 8), "image/label counts"),
    ("train_labels", 8, b"\x0a", "label count or digit"),
    ("test_images", 16, None, "image file size"),
    ("test_labels", 15, None, "label file size"),
])
def test_invalid_idx_preserves_previous_setup(mnist_project, tmp_path, role, offset, value, message):
    deployment = mnist_project / DEPLOYMENT
    original = deployment.read_bytes()
    broken = copy_files(mnist_project, tmp_path / "bad")
    with broken[role].open("r+b") as stream:
        stream.seek(offset)
        if value is None:
            stream.truncate()
        else:
            stream.write(value)
    with pytest.raises(ValueError, match=message):
        setup_data(mnist_project, broken)
    assert deployment.read_bytes() == original


def test_missing_file_preserves_previous_setup(mnist_project, tmp_path):
    original = deployed_files(mnist_project)
    broken = copy_files(mnist_project, tmp_path / "missing")
    broken["test_labels"].unlink()
    with pytest.raises(FileNotFoundError):
        setup_data(mnist_project, broken)
    assert deployed_files(mnist_project) == original


def test_failed_deployment_publication_preserves_original(mnist_project, tmp_path, monkeypatch):
    deployment = mnist_project / DEPLOYMENT
    link = mnist_project / CORPUS_PATH
    generation = link.resolve(strict=True)
    original = deployment.read_bytes()
    relocated = copy_files(mnist_project, tmp_path / "new")
    replace = os.replace

    def fail_replace(src, dst):
        if dst == link:
            raise OSError("deployment publication failed")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="deployment publication failed"):
        setup_data(mnist_project, relocated)
    assert deployment.read_bytes() == original
    assert link.resolve(strict=True) == generation


def test_dataset_split_membership_and_pixel_lookup_survive_repartition(mnist_project):
    initial = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    first_id = initial.create_version("first")
    updated = MnistDataset.build({"validation_size": 8}, root=mnist_project)
    next_id = updated.create_version("second")
    assert first_id != next_id
    assert updated.create_version("first") == first_id

    version = updated.open_version(first_id)
    for split, partition, indices in (("train", "train", range(20)),
                                      ("validation", "train", range(20, 24)),
                                      ("test", "test", range(8))):
        assert [s.sample_id for s in version.iter_samples(split=split)] == [f"{partition}/{i}" for i in indices]
    with pytest.raises(ValueError, match="Undefined MNIST split.*holdout"):
        list(version.iter_samples(split="holdout"))
    sample = version.get_sample("train/23")
    assert sample.metadata["label"] == 3
    assert sample.data.shape == (1, 28, 28) and sample.data.dtype == np.float32
    np.testing.assert_array_equal(sample.data, np.full((1, 28, 28), 75 / 255, dtype=np.float32))
    for unknown_id in ("test/8", "train/01", "train/-1", "validation/0"):
        with pytest.raises(KeyError):
            version.get_sample(unknown_id)
    assert [s.sample_id for s in updated.open_version(next_id).iter_samples(split="validation")] == [
        f"train/{i}" for i in range(16, 24)
    ]


@pytest.mark.parametrize("validation_size", [0, 24, True, 4.0])
def test_mnist_partition_cannot_empty_training_or_validation(mnist_project, validation_size):
    with pytest.raises(ValueError, match="validation_size.*nonempty"):
        MnistDataset.resolve_settings({"validation_size": validation_size}, root=mnist_project)


def test_open_mnist_version_keeps_its_pixels_and_labels_after_deployment_changes(mnist_project, tmp_path):
    original = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    first_id = original.create_version("before")
    opened = original.open_version(first_id)
    original_files = deployed_files(mnist_project)
    revised_files = copy_files(mnist_project, tmp_path / "revised")
    with revised_files["test_images"].open("r+b") as stream:
        stream.seek(16)
        stream.write(b"\xff")
    with revised_files["test_labels"].open("r+b") as stream:
        stream.seek(8)
        stream.write(b"\x09")
    setup_data(mnist_project, revised_files)
    for path in original_files.values():
        path.unlink()
    revised = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    next_id = revised.create_version("after")
    assert next_id != first_id and revised.create_version("before") == first_id

    old = opened.get_sample("test/0")
    new = revised.open_version(next_id).get_sample("test/0")
    assert (old.metadata["label"], old.data[0, 0, 0]) == (0, 0.0)
    assert (new.metadata["label"], new.data[0, 0, 0]) == (9, 1.0)
    with pytest.raises(ValueError, match="checksum mismatch: test_images"):
        revised.open_version(first_id)
    opened.close()


def test_open_mnist_uses_acquired_bytes_after_rewrites(mnist_project):
    settings = MnistDataset.resolve_settings({"validation_size": 4}, root=mnist_project)
    dataset = MnistDataset.build(settings, root=mnist_project)
    version = dataset.create_version("valid IDX")
    opened = dataset.open_version(version)
    paths = deployed_files(mnist_project)
    with paths["test_labels"].open("r+b") as stream:
        stream.seek(8)
        stream.write(b"\x09")
    assert [(s.sample_id, s.metadata["label"]) for s in opened.iter_samples(split="test")][:2] == [
        ("test/0", 0), ("test/1", 1),
    ]
    with pytest.raises(ValueError, match="checksum mismatch: test_labels"):
        dataset.open_version(version)

    with paths["test_images"].open("r+b") as stream:
        stream.seek(16)
        stream.write(b"\xff")
    with pytest.raises(ValueError, match="pixels changed.*test/0"):
        opened.get_sample("test/0")
    with paths["test_images"].open("r+b") as stream:
        stream.truncate(16)
    with pytest.raises(ValueError, match="pixels changed.*test/1"):
        opened.get_sample("test/1")
    opened.close()


@pytest.mark.parametrize("role", ["train_images", "train_labels", "test_images", "test_labels"])
def test_registration_and_read_both_check_each_idx_identity(mnist_project, role):
    settings = MnistDataset.resolve_settings({"validation_size": 4}, root=mnist_project)
    dataset = MnistDataset.build(settings, root=mnist_project)
    version = dataset.create_version("registered")
    path = deployed_files(mnist_project)[role]
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        value = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([value ^ 1]))
    for operation in (lambda: dataset.create_version("different request"), lambda: dataset.open_version(version),
                      lambda: dataset.verify_version(settings, mnist_project, version)):
        with pytest.raises(ValueError, match=f"checksum mismatch: {role}"):
            operation()
    with closing(sqlite3.connect(dataset.catalog)) as db:
        assert db.execute("SELECT id,version FROM requests").fetchall() == [("registered", version)]


def test_mnist_reads_require_registration_without_creating_it(mnist_project, monkeypatch):
    settings = MnistDataset.resolve_settings({"validation_size": 4}, root=mnist_project)
    original = MnistDataset.build(settings, root=mnist_project)
    version = original.create_version("registered")
    store = mnist_project.parent / "inputs-only/data/mock/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))

    dataset = MnistDataset.build(settings, root=mnist_project)
    with pytest.raises(KeyError, match="[Uu]nregistered"):
        dataset.open_version(version)
    with pytest.raises(KeyError, match="[Uu]nregistered"):
        dataset.verify_version(settings, mnist_project, version)
    assert not store.exists()
    assert dataset.create_version("register these files") == version
    assert dataset.open_version(version).get_sample("test/1").metadata["label"] == 1
    assert not (store / "inputs").exists()


def test_whole_store_checks_unused_mnist_version_without_work_or_idx(mnist_project):
    store = mnist_project / "data/mock/store"
    dataset = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    dataset.register_generated("content-only", content=[0.25])
    experiment = Experiment(store, source=mnist_project)
    experiment.branch()
    assert experiment.verify()["ready"]
    version = dataset.create_version("unused")
    for path in deployed_files(mnist_project).values():
        path.unlink()
    (mnist_project / DEPLOYMENT).unlink()
    assert experiment.verify()["ready"]
    assert not (mnist_project / DEPLOYMENT).exists()
    with pytest.raises(FileNotFoundError, match="MNIST files are not configured"):
        dataset.verify_version({}, mnist_project, version)

    with closing(sqlite3.connect(dataset.catalog)) as db, db:
        payload, = db.execute("SELECT idx_files FROM versions WHERE id=?", (version,)).fetchone()
        files = json.loads(payload)
        files["test_labels"]["sha256"] = "f" * 64
        invalid = json.dumps(files).encode()
        db.execute("UPDATE versions SET idx_files=? WHERE id=?", (invalid, version))
    report = experiment.verify()
    assert not report["ready"] and any("MNIST dataset version checksum mismatch" in i["reason"]
                                       for i in report["issues"])
    with pytest.raises(ValueError, match="MNIST dataset version checksum mismatch"):
        dataset.open_version(version)
    with closing(sqlite3.connect(dataset.catalog)) as db:
        assert db.execute("SELECT idx_files FROM versions WHERE id=?", (version,)).fetchone() == (invalid,)
