import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml


@pytest.fixture
def workspace():
    project = Path(__file__).resolve().parents[3]
    mock = project / "data/mock"
    store_parent = mock / "store"
    store_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="xor-api-", dir=store_parent) as scratch:
        work = mock / "work" / Path(scratch).name
        source = work / "project"
        configs = Path("tests/examples/xor/legacy")
        shutil.copytree(project / configs, source / configs)
        shutil.copyfile(project / "src/examples/xor/samples.csv", source / configs / "samples.csv")
        fast = {"extends": (configs / "inline.yaml").as_posix(),
                "components": {"trainer": {"settings": {"rounds": 2, "save_every": 1}}}}
        (source / "fast.yaml").write_text(yaml.safe_dump(fast))
        try:
            yield Path(scratch) / "original", source
        finally:
            shutil.rmtree(work, ignore_errors=True)


@pytest.fixture
def worker_workspace(workspace):
    _, source = workspace
    shutil.copy(Path(__file__).with_name("worker_cases.py"), source)
    return workspace
