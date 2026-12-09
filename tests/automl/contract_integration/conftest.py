import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from automl.experiment import Error, Store
from automl.experiment.manager import shutdown
from automl.paths import store_work_directory

from .support import training


MOCK = Path(__file__).resolve().parents[3] / "data/mock"
TERMINAL = {"succeeded", "failed", "interrupted"}


class Workspace:
    def __init__(self, root, directory):
        self.directory = directory
        self.project = root / "project"
        self.control = root / "control"
        self.control.mkdir()
        (self.control / "sample.txt").write_text("external sample")
        (self.project / "src").mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("fixture_components.py"),
                        self.project / "src/fixture_components.py")
        (self.project / "data").mkdir()
        (self.project / "data/control").symlink_to(self.control, target_is_directory=True)
        self.store = Store(directory)
        self.reader = Store(directory, read_only=True)

    @staticmethod
    def start_args(*, components=None, plan="train", **fields):
        return {
            "plan": plan,
            "components": training() if components is None else components,
            "external_corpora": [{"corpus_id": "control", "path": "data/control"}],
            **fields,
        }

    def start(self, *, request_id=None, **fields):
        result = self.store.start(request_id=request_id or uuid4().hex, project_root=self.project,
                                  **self.start_args(**fields))
        assert set(result.payload) == {"run_id"}
        assert result.blobs == {}
        return result.payload["run_id"]

    def entered(self, name, *, run_id=None):
        path = self.control / f"{name}.entered"
        deadline = time.monotonic() + 20
        while not path.is_file():
            if run_id is not None:
                status = self.reader.status(run_id=run_id).payload
                if status["state"] in TERMINAL:
                    pytest.fail(f"Run terminated before entering {name}: {status}; stderr={self.log(run_id, 'stderr')!r}")
            if time.monotonic() >= deadline:
                pytest.fail(f"Run did not enter {name}.")
            time.sleep(.015)
        return json.loads(path.read_text())

    def release(self, name):
        (self.control / f"{name}.release").touch()

    def wait(self, run_id, *, state="succeeded"):
        result = self.store.wait(run_id=run_id, timeout=20, request_id=uuid4().hex).payload
        assert result["state"] == state, (
            f"{result}, stderr={self.log(run_id, 'stderr')!r}" if result["state"] in TERMINAL else result
        )
        return result

    def log(self, run_id, name):
        items = self.reader.read(record="logs", run_id=run_id).payload["logs"]
        item, = [item for item in items if item["name"] == name]
        result = self.reader.read(record="log", log_id=item["log_id"])
        return result.blobs[result.payload["digest"]]

    def checkpoint(self, run_id):
        checkpoint, = self.reader.read(record="checkpoints", run_id=run_id).payload["checkpoints"]
        return checkpoint["checkpoint_id"]

    def unblock_all(self):
        for stamp in self.control.glob("*.entered"):
            self.release(stamp.stem)
        try:
            runs = self.reader.read(record="runs").payload["runs"]
        except Error as error:
            if error.code == "not_found":
                return
            raise
        for run in runs:
            if run["state"] in {"accepted", "running"}:
                self.store.stop(run_id=run["run_id"], request_id=uuid4().hex)
                final = self.store.wait(run_id=run["run_id"], timeout=10, request_id=uuid4().hex)
                assert final.payload["state"] in TERMINAL, f"Fixture process failed to exit: {final.payload}"

    def close(self):
        try:
            self.unblock_all()
        finally:
            shutdown(self.directory)
            work = store_work_directory(self.directory)
            if work.exists():
                shutil.rmtree(work)


@pytest.fixture
def workspace(tmp_path):
    store_parent = MOCK / "store"
    store_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=store_parent, prefix="contract-") as directory:
        case = Workspace(tmp_path, Path(directory))
        try:
            yield case
        finally:
            case.close()
