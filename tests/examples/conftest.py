"""Isolated example projects for dataset and worker tests."""

import shutil
import struct
from pathlib import Path

import pytest

from automl.experiment import Experiment
from examples.mnist.prepare import setup_data


@pytest.fixture
def mnist_project(tmp_path, monkeypatch):
    source = tmp_path / "project"
    files = {}
    for partition, count in (("train", 24), ("test", 8)):
        images = tmp_path / f"{partition} pixels" / "data.idx"
        labels_path = tmp_path / f"{partition} digits" / "targets.bin"
        labels = bytes(index % 10 for index in range(count))
        pixels = b"".join(bytes([digit * 25]) * (28 * 28) for digit in labels)
        images.parent.mkdir()
        labels_path.parent.mkdir()
        images.write_bytes(struct.pack(">4I", 2051, count, 28, 28) + pixels)
        labels_path.write_bytes(struct.pack(">2I", 2049, count) + labels)
        files.update({f"{partition}_images": images, f"{partition}_labels": labels_path})
    (source / "data/mock/work").mkdir(parents=True)
    (source / "data/work").symlink_to("mock/work", target_is_directory=True)
    setup_data(source, files)
    monkeypatch.setenv("AUTOML_STORE", str(source / "data/mock/store"))
    return source


@pytest.fixture
def recovery_experiment(mnist_project):
    examples_tests = Path(__file__).resolve().parent
    shutil.copytree(examples_tests / "mnist/legacy", mnist_project / "configs/examples/mnist")
    shutil.copytree(examples_tests / "xor/legacy", mnist_project / "tests/examples/xor/legacy")
    shutil.copy(examples_tests / "recovery_cases.py", mnist_project)
    return Experiment(mnist_project / "data/mock/store", source=mnist_project)
