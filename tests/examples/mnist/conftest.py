"""Experiment configured with the two MNIST examples."""

import shutil
from pathlib import Path

import pytest

from automl.experiment import Experiment, Store
from automl.experiment.manager import shutdown


@pytest.fixture
def mnist_experiment(mnist_project):
    shutil.copytree(Path(__file__).with_name("legacy"), mnist_project / "configs/examples/mnist")
    return Experiment(mnist_project / "data/mock/store", source=mnist_project)


@pytest.fixture
def mnist_store(mnist_project):
    repo = Path(__file__).resolve().parents[3]
    shutil.copytree(repo / "src/examples/mnist", mnist_project / "src/examples/mnist")
    shutil.copyfile(repo / "src/examples/__init__.py", mnist_project / "src/examples/__init__.py")
    shutil.copytree(repo / "configs/examples/mnist", mnist_project / "configs/examples/mnist")
    root = mnist_project / "data/mock/store"
    try:
        yield Store(root)
    finally:
        shutdown(root)
