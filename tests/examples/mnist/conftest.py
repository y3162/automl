"""Experiment configured with the two MNIST examples."""

import shutil
from pathlib import Path

import pytest

from automl.experiment import Experiment


@pytest.fixture
def mnist_experiment(mnist_project):
    configs = Path("configs/examples/mnist")
    repo = Path(__file__).resolve().parents[3]
    shutil.copytree(repo / configs, mnist_project / configs)
    return Experiment(mnist_project / "data/mock/store", source=mnist_project)
