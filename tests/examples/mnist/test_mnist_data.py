import hashlib
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing

import numpy as np
import pytest

from examples.mnist.data import MnistDataset
from examples.mnist.prepare import CORPUS, FILES, INDEX, setup_data


def test_make_setup_data_relinks_from_dotenv_and_rebuilds_identical_metadata(mnist_project, tmp_path):
    repo = Path(__file__).resolve().parents[3]
    shutil.copy(repo / "Makefile", mnist_project)
    (mnist_project / "scripts").mkdir()
    shutil.copy(repo / "scripts/setup_data.py", mnist_project / "scripts")
    corpus = (mnist_project / CORPUS).resolve()
    relocated = shutil.copytree(corpus, tmp_path / "relocated corpus")
    (mnist_project / ".env").write_text(f"MNIST_ROOT={shlex.quote(str(relocated))}\n")
    index = mnist_project / INDEX
    original = index.read_bytes()

    subprocess.run(["make", "setup-data", f"VENV_PYTHON={sys.executable}"],
                   cwd=mnist_project, check=True,
                   env={**os.environ, "PYTHONPATH": str(repo / "src")})

    assert (mnist_project / CORPUS).is_symlink()
    assert (mnist_project / CORPUS).resolve() == relocated
    assert index.read_bytes() == original
    with closing(sqlite3.connect(index)) as db:
        assert dict(db.execute("SELECT partition, COUNT(*) FROM samples GROUP BY partition")) == {
            "train": 24, "test": 8,
        }
        digests = dict(db.execute("SELECT filename, sha256 FROM files"))
    assert digests == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in corpus.iterdir()}


@pytest.mark.parametrize(("filename", "offset", "value", "message"), [
    (FILES["train"][0], 0, b"\xff", "magic number"),
    (FILES["train"][1], 3, b"\x03", "magic number"),
    (FILES["train"][0], 11, b"\x1b", "image dimensions"),
    (FILES["train"][0], 12, None, "IDX header"),
    (FILES["test"][1], 7, b"\x07", "image/label counts"),
    (FILES["test"][1], 8, b"\x0a", "digit"),
    (FILES["test"][1], 15, None, "label count"),
    (FILES["train"][0], 16, None, "image file size"),
])
def test_invalid_idx_preserves_previous_setup(mnist_project, tmp_path, filename, offset, value, message):
    link, index = mnist_project / CORPUS, mnist_project / INDEX
    initial = index.read_bytes()
    corpus = link.resolve()
    broken = shutil.copytree(corpus, tmp_path / "bad")
    with (broken / filename).open("r+b") as stream:
        stream.seek(offset)
        if value is None:
            stream.truncate()
        else:
            stream.write(value)
    with pytest.raises(ValueError, match=message):
        setup_data(mnist_project, broken)
    assert link.resolve() == corpus
    assert index.read_bytes() == initial


def test_failed_index_install_restores_original_link(mnist_project, tmp_path, monkeypatch):
    link, index = mnist_project / CORPUS, mnist_project / INDEX
    previous = link.readlink()
    initial = index.read_bytes()
    relocated = shutil.copytree(link, tmp_path / "new")
    replace = os.replace

    def fail_index_install(src, dst):
        if dst == index:
            raise OSError("index installation failed")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_index_install)
    with pytest.raises(OSError, match="index installation failed"):
        setup_data(mnist_project, relocated)
    assert link.readlink() == previous
    assert index.read_bytes() == initial


def test_dataset_split_membership_and_pixel_lookup_survive_repartition(mnist_project):
    initial = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    first_id = initial.create_version("first")
    updated = MnistDataset.build({"validation_size": 8}, root=mnist_project)
    next_id = updated.create_version("second")
    assert first_id != next_id
    assert updated.create_version("first") == first_id
    (mnist_project / INDEX).unlink()

    version = updated.open_version(first_id)
    for split, partition, indices in (("train", "train", range(20)),
                                      ("validation", "train", range(20, 24)),
                                      ("test", "test", range(8))):
        assert [s.sample_id for s in version.iter_samples(split=split)] == [f"{partition}/{i}" for i in indices]
    sample = version.get_sample("train/23")
    assert sample.metadata["label"] == 3
    assert sample.data.shape == (1, 28, 28) and sample.data.dtype == np.float32
    np.testing.assert_allclose(sample.data, 75 / 255)
    for unknown_id in ("test/8", "train/01", "train/-1", "validation/0"):
        with pytest.raises(KeyError):
            version.get_sample(unknown_id)
    assert [s.sample_id for s in updated.open_version(next_id).iter_samples(split="validation")] == [
        f"train/{i}" for i in range(16, 24)
    ]


@pytest.mark.parametrize("validation_size", [0, 24])
def test_mnist_partition_cannot_empty_training_or_validation(mnist_project, validation_size):
    with pytest.raises(ValueError, match="validation_size.*nonempty"):
        MnistDataset.build({"validation_size": validation_size}, root=mnist_project)


def test_open_mnist_version_keeps_its_pixels_and_labels_after_corpus_replacement(mnist_project, tmp_path):
    original = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    first_id = original.create_version("before")
    opened = original.open_version(first_id)
    revised_corpus = shutil.copytree((mnist_project / CORPUS).resolve(), tmp_path / "revised")
    images, labels = FILES["test"]
    with (revised_corpus / images).open("r+b") as stream:
        stream.seek(16)  # First pixel after the IDX image header.
        stream.write(b"\xff")
    with (revised_corpus / labels).open("r+b") as stream:
        stream.seek(8)
        stream.write(b"\x09")
    setup_data(mnist_project, revised_corpus)
    revised = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    next_id = revised.create_version("after")
    assert next_id != first_id and revised.create_version("before") == first_id

    old = opened.get_sample("test/0")
    new = revised.open_version(next_id).get_sample("test/0")
    assert (old.metadata["label"], old.data[0, 0, 0]) == (0, 0.0)
    assert (new.metadata["label"], new.data[0, 0, 0]) == (9, 1.0)
    with pytest.raises(ValueError, match="checksum mismatch"):
        revised.open_version(first_id)


def test_whole_store_checks_unused_mnist_version_without_the_external_idx(mnist_project):
    from automl.experiment import Experiment

    store = mnist_project / "data/mock/store"
    dataset = MnistDataset.build({"validation_size": 4}, root=mnist_project)
    version = dataset.create_version("unused")
    (mnist_project / CORPUS).unlink()
    (mnist_project / INDEX).unlink()
    experiment = Experiment(store, source=mnist_project)
    assert experiment.verify()["ready"]
    with sqlite3.connect(dataset.catalog) as db:
        db.execute("UPDATE versions SET validation_size=5 WHERE id=?", (version,))
    report = experiment.verify()
    assert not report["ready"] and any("MNIST dataset version" in i["reason"] for i in report["issues"])
