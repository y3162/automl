import hashlib
import importlib.util
import json
import os
import py_compile
import shutil
import subprocess
import sys
import zlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from .support import rejected, training


_TRAINER = """import os
from automl import runtime

class Component:
    def __init__(self, settings):
        self.settings = settings

class Trainer(Component):
    def run(self, components):
        from automl._provenance_example import VALUE as common
        from build_example import VALUE as dependency
        runtime.record_log("calculation", (common + "/" + dependency).encode())
        if self.settings.get("exit"):
            os._exit(42)
"""

_DEPENDENCY = """from ctypes import CDLL
from pathlib import Path

NATIVE = CDLL(str(Path(__file__).with_name("build_example_binary.so")))
VALUE = "dependency-a"
"""

_RUN = """import json
import sys
from automl.experiment import Store

store = Store(sys.argv[1])
request_id = sys.argv[3]
run_id = store.start(request_id=request_id, project_root=sys.argv[2], **json.load(sys.stdin)).payload["run_id"]
outcome = store.wait(run_id=run_id, timeout=60, request_id=request_id + "-wait").payload
print(json.dumps(outcome))
"""


_RELATIVE_TRAINER = """import os
from pathlib import Path
import runpy
import sys

from automl import runtime

class Trainer:
    def __init__(self, settings):
        self.settings = settings

    def run(self, components):
        path = Path(self.settings["path"])
        relative_path = os.path.relpath(path)
        if self.settings["zip_import"]:
            sys.path.insert(0, relative_path)
            from relative_fixture import VALUE
        else:
            VALUE = runpy.run_path(relative_path)["VALUE"]
        os.chdir(path.parent)
        runtime.record_log("calculation", VALUE.encode("ascii"))
"""


def _files(record):
    return {
        row["path"]: row
        for observation in record["environment_observations"]
        for row in observation["files"]
    }


def test_start_checks_component_names_in_runtime_import_context(workspace):
    (workspace.project / "src/platform.py").write_text(
        "class Trainer:\n"
        "    def __init__(self, settings):\n"
        "        self.settings = settings\n"
        "    def run(self, components):\n"
        "        pass\n",
        encoding="utf-8",
    )
    components = training()
    components[0]["class_name"] = "platform.Trainer"

    with rejected("invalid_config"):
        workspace.start(request_id="component", components=components)
    assert not (workspace.directory / "store.duckdb").exists()

    # The rejected request ID remains available to the corrected request.
    run_id = workspace.start(request_id="component")
    workspace.wait(run_id)


@pytest.mark.parametrize("kind", ["script", "zip-import", "zip-run-path"])
def test_run_records_relative_dependency_at_execution_directory(workspace, tmp_path, kind):
    path = tmp_path / ("dependency.py" if kind == "script" else "dependency.zip")
    value = "from relative dependency"
    source = f"VALUE = {value!r}\n"
    entry = "relative_fixture.py" if kind == "zip-import" else "__main__.py"
    if kind == "script":
        path.write_text(source, encoding="utf-8")
    else:
        with ZipFile(path, "w") as bundle:
            bundle.writestr(entry, source)
    (workspace.project / "src/relative_trainer.py").write_text(_RELATIVE_TRAINER, encoding="utf-8")
    components = training({"path": str(path), "zip_import": kind == "zip-import"})
    components[0]["class_name"] = "relative_trainer.Trainer"

    run_id = workspace.start(components=components)
    workspace.wait(run_id)
    assert workspace.log(run_id, "calculation") == value.encode("ascii")

    record = workspace.reader.read(record="run", run_id=run_id).payload
    files = _files(record)
    assert files[str(path)] == {
        "path": str(path), "modules": ["relative_fixture"] if kind == "zip-import" else [],
        "mapped": False, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    assert f"{path}/{entry}" not in files


def test_run_observes_a_native_library_loaded_from_the_source_archive(workspace):
    source = workspace.project / "src"
    library = source / "archived-library.so"
    shutil.copyfile(zlib.__file__, library)
    (source / "archive_trainer.py").write_text(
        """from ctypes import CDLL
from pathlib import Path

from automl import runtime

class Trainer:
    def __init__(self, settings):
        pass

    def run(self, components):
        path = Path(__file__).with_name("archived-library.so")
        loaded = CDLL(str(path))
        runtime.record_log("library-path", loaded._name.encode("utf-8"))
""",
        encoding="utf-8",
    )
    components = training()
    components[0]["class_name"] = "archive_trainer.Trainer"
    run_id = workspace.start(components=components)
    workspace.wait(run_id)

    result = workspace.reader.read(record="run", run_id=run_id)
    with ZipFile(BytesIO(result.blobs[result.payload["source_digest"]])) as archive:
        assert archive.read("src/archived-library.so") == library.read_bytes()
    path = workspace.log(run_id, "library-path").decode("utf-8")
    assert _files(result.payload)[path] == {
        "path": path, "modules": [], "mapped": True,
        "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }


def test_run_distinguishes_active_common_code_and_same_version_dependency_builds(workspace, tmp_path):
    launch_source = tmp_path / "launch-source"
    repository = Path(__file__).resolve().parents[3]
    shutil.copytree(repository / "src/automl", launch_source / "automl",
                    ignore=shutil.ignore_patterns("__pycache__"))
    common = launch_source / "automl/_provenance_example.py"
    common.write_text('VALUE = "common-a"\n')

    environment = tmp_path / "python"
    python = environment / "bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(Path(sys.executable).resolve())
    (environment / "pyvenv.cfg").write_text(
        f"home = {Path(sys.executable).resolve().parent}\ninclude-system-site-packages = false\n"
    )
    packages = environment / ("lib/python%d.%d/site-packages" % sys.version_info[:2])
    packages.mkdir(parents=True)
    # The synthetic environment provides Store's database dependency while
    # retaining its deliberately minimal package metadata.
    duckdb_package = Path(importlib.util.find_spec("duckdb").origin).parent
    duckdb_extension = Path(importlib.util.find_spec("_duckdb").origin)
    (packages / duckdb_package.name).symlink_to(duckdb_package, target_is_directory=True)
    (packages / duckdb_extension.name).symlink_to(duckdb_extension)
    distribution = packages / "build_example-1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text("Name: build-example\nVersion: 1.0\n")
    dependency = packages / "build_example.py"
    dependency.write_text(_DEPENDENCY)
    original_time = dependency.stat()
    py_compile.compile(str(dependency), doraise=True)
    native = packages / "build_example_binary.so"
    shutil.copyfile(zlib.__file__, native)

    (workspace.project / "src/fixture_components.py").write_text(_TRAINER)
    frozen_automl = workspace.project / "src/automl"
    frozen_automl.mkdir()
    (frozen_automl / "_provenance_example.py").write_text('VALUE = "project copy"\n')

    def run(request_id, expected_value, *, fail=False):
        args = workspace.start_args(components=training({"exit": fail}))
        result = subprocess.run(
            [str(python), "-S", "-P", "-c", _RUN, str(workspace.directory), str(workspace.project), request_id],
            env={**os.environ, "PYTHONPATH": str(launch_source), "PYTHONDONTWRITEBYTECODE": "1"},
            input=json.dumps(args), encoding="utf-8", capture_output=True, check=True, timeout=90,
        )
        outcome = json.loads(result.stdout)
        run_id = outcome["run_id"]
        assert outcome["state"] == ("failed" if fail else "succeeded"), workspace.log(run_id, "stderr")
        assert workspace.log(run_id, "calculation") == expected_value
        record = workspace.reader.read(record="run", run_id=run_id).payload
        assert record["packages"] == [{"distribution": "build-example", "run_id": run_id, "version": "1.0"}]
        assert record["execution_environment"]["common"]["path"] == str(launch_source / "automl")
        assert record["execution_environment"]["python"]["sha256"] == hashlib.sha256(
            python.read_bytes()
        ).hexdigest()
        assert _files(record)[str(dependency)] == {
            "path": str(dependency), "modules": ["build_example"], "mapped": False,
            "sha256": hashlib.sha256(dependency.read_bytes()).hexdigest(),
        }
        assert _files(record)[str(native)] == {
            "path": str(native), "modules": [], "mapped": True,
            "sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        }
        return record

    original = run("original", b"common-a/dependency-a")
    common.write_text('VALUE = "common-b"\n')
    changed_common = run("new-common", b"common-b/dependency-a")
    dependency.write_text(_DEPENDENCY.replace("dependency-a", "dependency-b"))
    os.utime(dependency, ns=(original_time.st_atime_ns, original_time.st_mtime_ns))
    with native.open("ab") as library:
        library.write(b"updated build\n")
    changed_dependency = run("new-dependency", b"common-b/dependency-b", fail=True)

    assert original["source_digest"] == changed_common["source_digest"] == changed_dependency["source_digest"]
    assert original["execution_environment"]["common"]["sha256"] != (
        changed_common["execution_environment"]["common"]["sha256"]
    )
    assert changed_common["execution_environment"] == changed_dependency["execution_environment"]
    for path in (str(dependency), str(native)):
        assert _files(original)[path]["sha256"] == _files(changed_common)[path]["sha256"]
        assert _files(changed_common)[path]["sha256"] != _files(changed_dependency)[path]["sha256"]
