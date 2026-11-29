"""Isolated example projects for dataset and worker tests."""

import shutil
import struct
from pathlib import Path

import pytest

from automl.experiment import Experiment
from examples.mnist.prepare import FILES, setup_data


@pytest.fixture
def mnist_project(tmp_path, monkeypatch):
    source = tmp_path / "project"
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for partition, count in (("train", 24), ("test", 8)):
        image_file, label_file = FILES[partition]
        labels = bytes(index % 10 for index in range(count))
        pixels = b"".join(bytes([digit * 25]) * (28 * 28) for digit in labels)
        (corpus / image_file).write_bytes(struct.pack(">4I", 2051, count, 28, 28) + pixels)
        (corpus / label_file).write_bytes(struct.pack(">2I", 2049, count) + labels)
    (source / "data/mock/work").mkdir(parents=True)
    (source / "data/work").symlink_to("mock/work", target_is_directory=True)
    setup_data(source, corpus)
    monkeypatch.setenv("AUTOML_STORE", str(source / "data/mock/store"))
    return source


@pytest.fixture
def recovery_experiment(mnist_project):
    examples_tests = Path(__file__).resolve().parent
    configs = Path("configs/examples")
    shutil.copytree(examples_tests.parents[1] / configs, mnist_project / configs)
    shutil.copy(examples_tests / "recovery_cases.py", mnist_project)
    return Experiment(mnist_project / "data/mock/store", source=mnist_project)
