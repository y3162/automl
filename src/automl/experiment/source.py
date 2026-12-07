"""Deterministic archives and import environments for experiment components."""

from __future__ import annotations

import importlib
import importlib.machinery
import inspect
import io
import os
import shutil
import site
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from zlib import crc32

from automl.paths import STORE_STAGING_PREFIX, store_work_directory

from .values import Error, json_text, parse_json


_SOURCE_DIRECTORIES = ("src", "recipes")
_WRITER_SRC = Path(__file__).resolve().parents[2]
_UTF8 = 1 << 11
_ZIP_VERSION = 20
_DOS_EPOCH = (1 << 5) | 1
_ZIP_LOCAL = struct.Struct("<4s5H3I2H")
_ZIP_CENTRAL = struct.Struct("<4s6H3I5H2I")
_ZIP_END = struct.Struct("<4s4H2IH")


def _skip_file(name: str) -> bool:
    return (name in {".env", ".git", ".venv", ".venvs", "__pycache__"}
            or name.startswith((".automl-preparing-", STORE_STAGING_PREFIX))
            or name.endswith((".egg-info", ".pyc", ".pyo")))


def _raise_walk_error(error: OSError) -> None:
    raise error


def _source_files(project: Path, exclusions: set[Path]):
    for name in _SOURCE_DIRECTORIES:
        root = project / name
        if root in exclusions or root.is_symlink() or not root.is_dir():
            continue
        for directory, children, files, fd in os.fwalk(root, onerror=_raise_walk_error):
            directory = Path(directory)
            if "pyvenv.cfg" in files:
                children.clear()
                continue
            children[:] = [child for child in children
                           if directory / child not in exclusions and not _skip_file(child)]
            for filename in files:
                file = directory / filename
                if file in exclusions or _skip_file(filename):
                    continue
                mode = os.stat(filename, dir_fd=fd, follow_symlinks=False).st_mode
                if not stat.S_ISREG(mode):
                    continue
                path = file.relative_to(project).as_posix()
                # Keep the directory descriptor and refuse a link substituted during capture.
                source_fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                    dir_fd=fd)
                with os.fdopen(source_fd, "rb") as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        raise ValueError(f"Source file {path!r} changed during capture")
                    yield path, stream.read()


def _zip(files: list[tuple[str, bytes]]) -> bytes:
    """Write seek-free ZIP32 with the same local and central header metadata."""
    archive = io.BytesIO()
    central = io.BytesIO()
    for filename, content in files:
        name = filename.encode("utf-8")
        size = len(content)
        offset = archive.tell()
        checksum = crc32(content)
        # Both headers share version needed, flags, method, DOS time/date,
        # CRC, compressed/uncompressed sizes, and name/extra lengths.
        metadata = (_ZIP_VERSION, _UTF8, zipfile.ZIP_STORED, 0, _DOS_EPOCH,
                    checksum, size, size, len(name), 0)
        archive.write(_ZIP_LOCAL.pack(b"PK\x03\x04", *metadata))
        archive.write(name)
        archive.write(content)
        # Version made by uses MS-DOS (0), and the remaining auxiliary fields
        # (comment length, disk number, internal/external attributes) are zero.
        central.write(_ZIP_CENTRAL.pack(b"PK\x01\x02", _ZIP_VERSION, *metadata,
                                        0, 0, 0, 0, offset))
        central.write(name)
    central_offset = archive.tell()
    archive.write(central.getbuffer())
    archive.write(_ZIP_END.pack(b"PK\x05\x06", 0, 0, len(files), len(files),
                                central.tell(), central_offset, 0))
    return archive.getvalue()


def capture_source(
    project_root: Path | str, store_dir: Path | str, *,
    external_targets: Iterable[str] = (), staging_directory: Path | None = None,
) -> bytes:
    """Snapshot regular files from the component source tree and project recipes."""
    try:
        project = Path(project_root).resolve(strict=True)
        if not project.is_dir():
            raise ValueError("The project root must be a directory")
        store = Path(store_dir).resolve()
        exclusions = {store, store_work_directory(store)}
        # The link targets were already resolved during acceptance. Use those
        # paths for both capture exclusions and the links in the frozen tree.
        targets = {Path(target) for target in external_targets}
        exclusions.update(targets)
        for name in _SOURCE_DIRECTORIES:
            root = project / name
            if any(root.is_relative_to(target) for target in targets):
                exclusions.add(root)
        if staging_directory is not None:
            exclusions.add(staging_directory.resolve())
        files = sorted(_source_files(project, exclusions))
        return _zip(files)
    except (OSError, RuntimeError, TypeError, ValueError, struct.error) as exc:
        raise Error("invalid_config", f"Project source could not be captured ({exc}).") from exc


def _relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or path.as_posix() != value or "\x00" in value):
        raise ValueError(f"Expected a canonical project-relative path, got {value!r}")
    return path


def extract_source(archive: bytes, tree: Path) -> None:
    """Unpack bytes already verified against their store digest."""
    try:
        if tree.is_symlink() or (tree.exists() and any(tree.iterdir())):
            raise ValueError("The source directory must be empty and private")
        tree.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            if bundle.comment:
                raise ValueError("The source archive has a comment")
            previous = ""
            for member in bundle.infolist():
                filename = member.orig_filename
                path = _relative_path(filename)
                if (filename <= previous or member.flag_bits != _UTF8
                        or member.compress_type != zipfile.ZIP_STORED
                        or member.date_time != (1980, 1, 1, 0, 0, 0)
                        or member.external_attr or member.extra or member.comment):
                    raise ValueError(f"Source archive entry {filename!r} does not match the required ZIP format")
                previous = filename
                destination = tree / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise Error("invalid_store", f"Source archive could not be extracted ({exc}).") from exc


def _external_paths(paths) -> list[PurePosixPath]:
    try:
        relative = {_relative_path(path) for path in paths}
        sorted_paths = sorted(relative)
        for path in sorted_paths:
            if len(path.parts) < 2 or path.parts[0] != "data":
                raise ValueError(f"External corpus path {str(path)!r} must be under data/")
            if relative.intersection(path.parents):
                raise ValueError(f"External corpus path {str(path)!r} overlaps another link")
        return sorted_paths
    except (TypeError, ValueError) as exc:
        raise Error("invalid_request", f"{exc}.") from exc


def resolve_external_corpora(project_root: Path | str, external_corpora: list[dict]) -> dict[str, str]:
    """Resolve the requested symlinks once before the run is accepted."""
    paths = _external_paths(entry["path"] for entry in external_corpora)
    resolved = {}
    for path in paths:
        link = Path(project_root) / path
        try:
            source = (link.parent / link.readlink()).resolve(strict=True)
            if not source.is_file() and not source.is_dir():
                raise ValueError("A corpus link must target a file or directory")
        except (OSError, RuntimeError, ValueError) as exc:
            raise Error("invalid_config", f"External corpus link {str(path)!r} could not be resolved ({exc}).") from exc
        resolved[path.as_posix()] = str(source)
    return resolved


def install_external_corpora(tree: Path, links: dict[str, str]) -> None:
    """Recreate accepted links inside the private source directory."""
    for path in _external_paths(links):
        destination = tree / path
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(links[path.as_posix()])
        except OSError as exc:
            raise Error("invalid_config", f"External corpus link {str(path)!r} could not be installed ({exc}).") from exc


def _site_packages() -> list[str]:
    # In Python <3.14, -S suppresses venv prefix discovery. The executable
    # still identifies the active venv and its installed dependencies.
    venv = Path(sys.executable).absolute().parent.parent
    if (venv / "pyvenv.cfg").is_file():
        return site.getsitepackages([str(venv)])
    paths = sysconfig.get_paths()
    return [paths["purelib"], paths["platlib"]]


def process_environment(tree: Path | None = None, *, workspace: Path | None = None) -> dict[str, str]:
    """Supply writer and dependency paths to Python before child bootstrap."""
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPLATLIBDIR", "PYTHON_PRESITE", "PYTHONPYCACHEPREFIX", "AUTOML_STORE"):
        env.pop(name, None)
    env.update(PYTHONPATH=os.pathsep.join(dict.fromkeys([str(_WRITER_SRC), *_site_packages()])),
               PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1")
    if tree is not None:
        tree = tree.resolve()
        env["PWD"] = str(tree)
        workspace = tree.parent
    if workspace is not None:
        # Load Python source in each process rather than shared
        # timestamp-based bytecode caches.
        env["PYTHONPYCACHEPREFIX"] = str(workspace / "python-cache")
    return env


def process_command(module: str, *args: object) -> list[str]:
    return [sys.executable, "-u", "-S", "-P", "-m", module, *map(str, args)]


def pin_project_imports(tree: Path) -> None:
    """Keep the already loaded writer package and use frozen project imports."""
    source = str(tree.resolve() / "src")
    dependency_paths = _site_packages()
    if str(_WRITER_SRC) not in dependency_paths:
        sys.path[:] = [path for path in sys.path if path != str(_WRITER_SRC)]
    sys.path.insert(0, source)


def _module_from_source(name: str, source: Path) -> None:
    # Look for a frozen candidate before imports can execute installed code.
    # This also permits components in implicit namespace packages.
    module = source.joinpath(*name.split("."))
    for suffix in importlib.machinery.all_suffixes():
        if (module.with_suffix(suffix).is_file() or
                (module / ("__init__" + suffix)).is_file()):
            return
    raise ImportError(f"Module {name!r} is absent from the source archive")


def load_component(class_name: str, tree: Path) -> type:
    source = tree.resolve() / "src"
    try:
        module_name, _, name = class_name.rpartition(".")
        if not module_name or not all(part.isidentifier() for part in class_name.split(".")):
            raise ValueError("Expected a dotted class name")
        _module_from_source(module_name, source)
        module = importlib.import_module(module_name)
        component = getattr(module, name)
        if not isinstance(component, type) or inspect.isabstract(component):
            raise TypeError("Expected a concrete class")
        for item in (module, component):
            if not Path(inspect.getfile(item)).resolve().is_relative_to(source):
                raise ImportError("Component implementation must be inside the frozen src directory")
        return component
    except Exception as exc:
        raise Error("invalid_config", f"Component class {class_name!r} could not be loaded ({exc}).") from exc


def _probe_components(complete: Path) -> None:
    components = parse_json(sys.stdin.buffer.read().decode("utf-8"))
    tree = Path.cwd()
    pin_project_imports(tree)
    for component in components:
        implementation = load_component(component["class_name"], tree)
        try:
            signature = inspect.signature(implementation)
        except (TypeError, ValueError):
            # Some extension types expose no signature.
            continue
        try:
            signature.bind(component["settings"])
        except TypeError as exc:
            raise Error("invalid_config", f"Settings for component {component['name']!r} could not be bound ({exc}).") from exc
    complete.touch()


def verify_components(
    archive: bytes, components: list[dict], external_links: dict[str, str], *, work_dir: Path
) -> None:
    """Check frozen class and constructor references without constructing components."""
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work_dir, prefix="config-") as directory:
            tree = Path(directory) / "project"
            complete = Path(directory) / "complete"
            extract_source(archive, tree)
            install_external_corpora(tree, external_links)
            command = [sys.executable, "-u", "-S", "-P", "-c",
                       "import sys; from pathlib import Path; "
                       "from automl.experiment.source import _probe_components; "
                       "_probe_components(Path(sys.argv[1]))", str(complete)]
            result = subprocess.run(command, cwd=tree, env=process_environment(tree),
                                    input=json_text(components).encode("utf-8"),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
            if result.returncode or not complete.is_file():
                lines = result.stderr.decode(errors="replace").splitlines()
                detail = lines[-1] if lines else "The probe exited before resolving all components"
                raise Error("invalid_config", f"Experiment components could not be resolved ({detail}).")
    except OSError as exc:
        raise Error("invalid_config", f"Experiment components could not be checked ({exc}).") from exc
