"""Freeze the code, dependencies and input bytes needed to replay a run."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import site
import stat
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import yaml

from automl.dataset.catalog import retain_blob
from automl.paths import sync_path, work_directory

from .dependencies import compare_environment, environment as _environment
from .errors import ExperimentError


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_digest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"Invalid SHA-256 identifier {value!r}")
    return value


def _json_bytes(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def manifest_digest(manifest: Mapping) -> str:
    """Fingerprint the full manifest for the accepted run's database record."""
    return hashlib.sha256(_json_bytes(manifest)).hexdigest()


def _source_entries(path: Path, name: Path, excluded, ancestors: frozenset[Path] = frozenset()):
    if (path.name.startswith(".") or path.name == "__pycache__"
            or path.name.endswith((".egg-info", ".pyc", ".pyo"))):
        return
    if path.is_dir():
        resolved = path.resolve()
        if resolved in excluded or (path / "pyvenv.cfg").exists():
            return
        if resolved in ancestors:
            raise ValueError(f"Loop in source tree at {name}")
        for child in sorted(path.iterdir()):
            yield from _source_entries(child, name / child.name, excluded, ancestors | {resolved})
    elif path.is_file():
        yield name, path
    else:
        raise ValueError(f"Unreadable or unsupported source entry at {name}")


def _namespace_package(path: Path, excluded) -> bool:
    """PEP 420 also permits importable root packages without __init__.py."""
    if (not path.name.isidentifier() or not path.is_dir()
            or path.name in {"data", "venvs", "node_modules", "build", "dist"}):
        return False
    for directory, children, filenames in os.walk(path):
        if Path(directory).resolve() in excluded or "pyvenv.cfg" in filenames:
            children.clear()
            continue
        if any(name.endswith(".py") and name[:-3].isidentifier() for name in filenames):
            return True
        children[:] = [name for name in children if name.isidentifier() and name != "__pycache__"]
    return False


def _project_files(project: Path, store: Path):
    """Include the working tree's active files, independent of Git availability."""
    excluded = {store, _work_directory(store)}
    for path in sorted(project.iterdir()):
        if (path.name == "src" or path.suffix == ".py" or (path / "__init__.py").is_file()
                or _namespace_package(path, excluded)):
            yield from _source_entries(path, Path(path.name), excluded)

    # A project may use the installed AutoML and XOR packages alongside its own
    # modules. Bundle those packages without adding the live checkout to sys.path.
    library = Path(__file__).resolve().parents[2]
    for package in ("automl", "examples"):
        bundled = library / package
        if (bundled.is_dir() and not (project / package).exists()
                and not (project / "src" / package).exists()):
            yield from _source_entries(bundled, Path("src") / package, excluded)


def capture_source(root: Path | str, source: Path | str, *, staging_directory=None) -> str:
    """Publish a deterministic archive and return its content address."""
    directory = Path(root) / "sources"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f".{staging_directory.name}-" if staging_directory else "tmp"
    with tempfile.NamedTemporaryFile(dir=directory, prefix=prefix, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with zipfile.ZipFile(staging, "w") as bundle:
            for name, path in _project_files(Path(source).resolve(), Path(root).resolve()):
                member = zipfile.ZipInfo(name.as_posix())
                member.create_system = 3
                member.compress_type = zipfile.ZIP_DEFLATED
                executable = path.stat().st_mode & 0o111
                member.external_attr = (stat.S_IFREG | (0o755 if executable else 0o644)) << 16
                with path.open("rb") as data, bundle.open(member, "w", force_zip64=True) as target:
                    shutil.copyfileobj(data, target)
        identity = _digest(staging)
        final = directory / (identity + ".zip")
        if not final.exists():
            os.replace(staging, final)
        elif _digest(final) != identity:
            raise ValueError(f"Stored source archive is damaged: {identity}")
        sync_path(final)
        sync_path(directory)
        return identity
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise ExperimentError("invalid_config", f"Could not freeze project source: {error}") from error
    finally:
        staging.unlink(missing_ok=True)


@contextmanager
def source_publication(root: Path, *, exclusive=False):
    """Coordinate Dataset source publication with explicit source collection."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".sources.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB if exclusive else fcntl.LOCK_SH)
        except BlockingIOError as exc:
            raise ExperimentError("invalid_request", "Dataset source publication is active") from exc
        yield


@contextmanager
def _source_archive(root: Path, source_id: str):
    path = root / "sources" / (_check_digest(source_id) + ".zip")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source_id:
            raise ValueError(f"Source archive does not match its SHA-256: {source_id}")
        stream.seek(0)
        with zipfile.ZipFile(stream) as bundle:
            yield bundle


def _archive_files(bundle: zipfile.ZipFile):
    names = set()
    for entry in bundle.infolist():
        path = PurePosixPath(entry.filename)
        if (entry.filename != path.as_posix() or path.is_absolute()
                or ".." in path.parts or not path.parts or entry.filename in names
                or not stat.S_ISREG(entry.external_attr >> 16)):
            raise ValueError(f"Invalid entry in project archive: {entry.filename!r}")
        names.add(entry.filename)
        yield entry


def _work_directory(root: Path) -> Path:
    return work_directory(root, fallback=root.parent / "work" / root.name) / "automl-source"


def source_id_for_tree(root: Path, tree: Path) -> str | None:
    """Find the source address of a published physical import tree."""
    work = _work_directory(root.resolve())
    if tree.parent.parent == work / "generations" and tree.name.startswith("tree-"):
        return _check_digest(tree.parent.name)
    return None


def _matches(directory: Path, bundle: zipfile.ZipFile, entries: list[zipfile.ZipInfo]) -> bool:
    if not directory.is_dir() or directory.is_symlink():
        return False
    files = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            return False
        if path.is_file():
            files.add(path.relative_to(directory).as_posix())
    if files != {entry.filename for entry in entries}:
        return False
    for entry in entries:
        path = directory / entry.filename
        if (path.stat().st_size != entry.file_size
                or bool(path.stat().st_mode & 0o111) != bool((entry.external_attr >> 16) & 0o111)):
            return False
        with bundle.open(entry) as original:
            if _digest(path) != hashlib.file_digest(original, "sha256").hexdigest():
                return False
    return True


def verify_source_tree(root: Path | str, source_id: str, tree: Path) -> None:
    """Check the physical generation this consumer used, without refreshing it."""
    try:
        with _source_archive(Path(root), source_id) as bundle:
            if not _matches(tree, bundle, list(_archive_files(bundle))):
                raise ValueError("Frozen extraction differs from the source archive")
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise ExperimentError("source_inconsistency", str(error), source_id=source_id) from error


def _publish_tree(directory: Path, bundle: zipfile.ZipFile, entries) -> Path:
    tree = Path(tempfile.mkdtemp(dir=directory, prefix="tree-"))
    try:
        for entry in entries:
            path = tree / entry.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as inp, path.open("xb") as out:
                shutil.copyfileobj(inp, out)
            path.chmod((entry.external_attr >> 16) & 0o555)
        with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as stream:
            pointer = Path(stream.name)
            try:
                stream.write(tree.name)
                stream.flush()
                os.replace(pointer, directory / "current")
            finally:
                pointer.unlink(missing_ok=True)
        return tree
    except BaseException:
        shutil.rmtree(tree, ignore_errors=True)
        raise


def restore_source(root: Path | str, source_id: str) -> Path:
    """Return a verified generation whose path will remain stable for its consumers."""
    root = Path(root).resolve()
    try:
        directory = _work_directory(root) / "generations" / _check_digest(source_id)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "lock").open("a") as lock, _source_archive(root, source_id) as bundle:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = list(_archive_files(bundle))
            try:
                name = (directory / "current").read_text()
                if re.fullmatch(r"tree-[a-z0-9_]+", name) and _matches(directory / name, bundle, entries):
                    return directory / name
            except (OSError, UnicodeError):
                pass
            # Existing consumers keep the physical tree they were given.
            return _publish_tree(directory, bundle, entries)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise ExperimentError("invalid_config", f"Cannot restore project source: {error}",
                              source_id=source_id) from error


def process_environment(code_project: Path | str, *, root: Path | str | None = None) -> dict[str, str]:
    """Import only the frozen project and venv dependencies in a python -S child."""
    code = Path(code_project).resolve()
    dependencies = sysconfig.get_paths()
    packages = [dependencies["purelib"], dependencies["platlib"]]
    # A nested Python <3.14 -S worker reports the base prefix. Its
    # executable still identifies the venv that the parent selected.
    venv = Path(sys.executable).absolute().parent.parent
    if (venv / "pyvenv.cfg").is_file():
        packages = site.getsitepackages([str(venv)])
    paths = (str(code / "src"), str(code), *packages)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(dict.fromkeys(paths)),
               PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1")
    if root is not None:
        env["AUTOML_STORE"] = str(Path(root).resolve())
    return env


def _retain_input(directory: Path, record: Mapping, project: Path, staging_directory) -> dict:
    fingerprint = _check_digest(record["sha256"])
    retain_blob(directory.parent, fingerprint, project / Path(record["path"]), staging_directory=staging_directory)
    return {"component": record["component"], "sha256": fingerprint}


def build_manifest(source_id: str, config: Mapping, inputs: Sequence[Mapping] | None = None,
                   *, root: Path | str | None = None, source: Path | str | None = None, environment=None,
                   staging_directory=None) -> dict:
    """Pin the validated config, input blobs, admission environment and exact code."""
    retained = []
    try:
        if inputs:
            if root is None or source is None:
                raise ValueError("A store and project are required to retain dataset input files")
            directory = Path(root) / "inputs"
            directory.mkdir(parents=True, exist_ok=True)
            retained = [_retain_input(directory, record, Path(source), staging_directory) for record in inputs]
        env = _environment() if environment is None else dict(environment)
        if missing := [name for name, version in env.items() if version is None]:
            raise ValueError(f"Missing required dependencies: {missing}")
        return {
            "version": 1,
            "source_id": _check_digest(source_id),
            "config_sha256": hashlib.sha256(_json_bytes(config)).hexdigest(),
            "inputs": retained,
            "environment": env,
            **({"environment_basis": "admission"} if environment is not None else {}),
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ExperimentError("invalid_config", f"Cannot record replay conditions: {error}") from error


def _run_directory(root: Path | str, run_id: str) -> Path:
    if not isinstance(run_id, str) or run_id in ("", ".", "..") or Path(run_id).name != run_id:
        raise ExperimentError("invalid_request", "Invalid run identifier", run_id=run_id)
    return Path(root) / "runs" / run_id


def write_manifest(root: Path | str, run_id: str, manifest: Mapping) -> None:
    directory = _run_directory(root, run_id)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        path = Path(stream.name)
    try:
        path.write_bytes(_json_bytes(manifest) + b"\n")
        sync_path(path)
        os.replace(path, directory / "replay.json")
        sync_path(directory)
    finally:
        path.unlink(missing_ok=True)


def read_manifest(root: Path | str, run_id: str) -> dict:
    path = _run_directory(root, run_id) / "replay.json"
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict):
            raise ValueError("expected JSON object")
        if type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("missing or unsupported format version")
        for field in ("source_id", "config_sha256"):
            _check_digest(data[field])
        if not isinstance(data["inputs"], list):
            raise ValueError("expected an input list")
        for item in data["inputs"]:
            if not isinstance(item, dict) or not isinstance(item.get("component"), str) or not item["component"]:
                raise ValueError("missing input component")
            _check_digest(item["sha256"])
        environment = data["environment"]
        required = {"python", "implementation", "numpy", "PyYAML"}
        if not isinstance(environment, dict) or not required.issubset(environment):
            raise ValueError("missing required dependency environment")
        if any(not isinstance(version, str) or not version for version in environment.values()):
            raise ValueError("missing dependency version in recorded environment")
        if data.get("environment_basis") not in (None, "admission"):
            raise ValueError("unknown basis for dependency environment")
        return data
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise ExperimentError("invalid_request", f"Unreadable replay manifest: {error}",
                              run_id=run_id) from error


def _verify_versions(root, source_id, source, config, versions):
    """Execute the recorded Dataset's read-only hook with its frozen dependencies."""
    tree = restore_source(root, source_id)
    script = Path(__file__).with_name("verify_versions.py").resolve()
    request = {"source": str(Path(source).resolve()), "components": config["components"],
               "versions": versions}
    result = subprocess.run([sys.executable, "-S", "-P", str(script)], cwd=tree,
                            env=process_environment(tree, root=root), input=_json_bytes(request),
                            capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace")[-4096:] or "Version checker failed")
    return json.loads(result.stdout)


def _probe_environment(root, tree, config, recorded):
    script = Path(__file__).with_name("dependencies.py").resolve()
    result = subprocess.run([sys.executable, "-S", "-P", str(script)], cwd=tree,
                            env=process_environment(tree, root=root),
                            input=_json_bytes({"recorded": recorded, "config": config}),
                            capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace")[-4096:] or "Dependency checker failed")
    return json.loads(result.stdout)


def accepted_config(root, run_id, manifest, database_config):
    try:
        config = yaml.safe_load((_run_directory(root, run_id) / "config.yaml").read_bytes())
        expected = _check_digest(manifest["config_sha256"])
        if manifest_digest(config) != expected or manifest_digest(database_config) != expected:
            raise ValueError("Resolved config differs between accepted digest, database and YAML")
        return config
    except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError) as exc:
        raise ExperimentError("invalid_request", str(exc), run_id=run_id) from exc


def accepted_replay(root, record):
    """Read the source and configuration bound to the accepted run."""
    run = record["id"]
    manifest = read_manifest(root, run)
    if (manifest["source_id"] != record.get("source_id")
            or manifest_digest(manifest) != record.get("manifest_sha256")):
        raise ExperimentError("invalid_request", "Missing or inconsistent accepted replay manifest", run_id=run)
    return manifest, accepted_config(root, run, manifest, record["config"])


def record_worker_environment(store, record):
    """Observe versions in the claimed worker, before executing its plan."""
    manifest, config = accepted_replay(store.root, record)
    expected = manifest["environment"]
    current = _environment(expected)
    issues = compare_environment(expected, current, config)
    with store.transaction(write=True) as db:
        store.update_run(db, record["id"], execution_environment=current)
        store.event(db, record["id"], "execution_environment_recorded",
                    {"environment": current, "diagnostics": issues})
    failures = [issue for issue in issues if issue.get("severity") != "warning"]
    if failures:
        raise ExperimentError("invalid_config", "Worker dependency requirements are incompatible", issues=failures)


def require_source_execution(record):
    """Exclude outputs of a process whose actual frozen tree was inconsistent."""
    failure = record.get("worker_error") or {}
    if failure.get("code") == "source_inconsistency":
        raise ExperimentError("source_inconsistency", failure["message"], run_id=record["id"],
                              source_id=record.get("source_id"))


def verify_worker_environment(db, record, *, warn_legacy=False):
    key = {"run_id": record["id"], "item": "environment"}
    try:
        observed = [json.loads(row[0])["environment"] for row in db.execute(
            "SELECT payload FROM events WHERE run_id=? AND kind='execution_environment_recorded'", (record["id"],),
        )]
    except (ValueError, KeyError, TypeError):
        return [{**key, "reason": "Unreadable worker environment ledger event"}]
    ledger = record.get("execution_environment")
    if ledger is not None or observed:
        if observed != [ledger] or not isinstance(ledger, dict) or any(
            not isinstance(name, str) or not name
            or version is None and record["status"] == "succeeded"
            or version is not None and (not isinstance(version, str) or not version)
            for name, version in ledger.items()
        ) or not {"python", "implementation", "numpy", "PyYAML"} <= ledger.keys():
            return [{**key, "reason": "Worker environment ledger disagrees with its history"}]
    elif record.get("execution_environment_expected") and record["status"] == "succeeded":
        return [{**key, "reason": "Successful run is missing its worker environment ledger"}]
    elif warn_legacy and record.get("pid") is not None and not record.get("execution_environment_expected"):
        return [{**key, "severity": "warning",
                 "reason": "This frozen runtime reports its admission environment only"}]
    return []


def verify_replay(root: Path | str, run_id: str, source: Path | str,
                  *, check_environment: bool = True, versions: Mapping | None = None,
                  expected_manifest: str | None = None, database_config=None, expected_source=None,
                  execution_environment=None) -> list[dict]:
    """Verify portable materials and optionally check the run's logical dataset versions."""
    root = Path(root)
    issues = []

    def report(item, reason, **details):
        issues.append({"run_id": run_id, "item": item, "reason": str(reason), **details})

    manifest_valid = True
    try:
        manifest = read_manifest(root, run_id)
        if expected_manifest is not None:
            actual_manifest = manifest_digest(manifest)
            if actual_manifest != expected_manifest:
                manifest_valid = False
                report("replay", "Replay manifest differs from the accepted run",
                       recorded=expected_manifest, current=actual_manifest)
    except (ValueError, ExperimentError) as error:
        report("replay", error)
        return issues

    source_valid = False
    try:
        if expected_source is not None and manifest["source_id"] != expected_source:
            raise ValueError("Source differs from the accepted run")
        with _source_archive(root, manifest["source_id"]) as bundle:
            list(_archive_files(bundle))
            if bad_entry := bundle.testzip():
                raise ValueError(f"Corrupted source entry {bad_entry}")
        source_valid = True
    except (TypeError, KeyError, ValueError, OSError, zipfile.BadZipFile) as error:
        report("source_id", error)

    config_valid = False
    try:
        config = yaml.safe_load((_run_directory(root, run_id) / "config.yaml").read_bytes())
        expected = _check_digest(manifest["config_sha256"])
        actual = hashlib.sha256(_json_bytes(config)).hexdigest()
        if actual != expected or (database_config is not None and manifest_digest(database_config) != expected):
            report("config_sha256", "Resolved config differs", recorded=expected, current=actual)
        else:
            config_valid = True
    except (TypeError, KeyError, ValueError, OSError, yaml.YAMLError) as error:
        report("config_sha256", error)

    for record in manifest["inputs"]:
        expected = record["sha256"]
        try:
            actual = _digest(root / "inputs" / expected)
            if actual != expected:
                report("input", "Retained dataset bytes differ", recorded=expected, current=actual,
                       component=record["component"])
        except OSError as error:
            report("input", error, input=record)

    if execution_environment is not None and (
        not isinstance(execution_environment, dict) or execution_environment.keys() != manifest["environment"].keys()
    ):
        report("environment", "Worker environment ledger disagrees with the accepted dependency names")
        return issues
    if check_environment and source_valid and manifest_valid:
        saved = manifest["environment"] if execution_environment is None else execution_environment
        try:
            tree = restore_source(root, manifest["source_id"])
            for issue in _probe_environment(root, tree, config if config_valid else {}, saved):
                report(**issue)
        except (TypeError, KeyError, ValueError, OSError, ExperimentError) as error:
            report("environment", error)
        if versions and source_valid and config_valid and manifest_valid:
            try:
                for issue in _verify_versions(root, manifest["source_id"], source, config, versions):
                    report("dataset_version", **issue)
            except (TypeError, KeyError, ValueError, OSError, ExperimentError) as error:
                report("dataset_version", error)
    return issues
