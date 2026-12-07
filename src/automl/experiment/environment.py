"""Identify the code and dependency builds visible in the run child."""

from __future__ import annotations

import hashlib
import os
import platform
import stat
import sys
import zipimport
from pathlib import Path
from types import ModuleType
from zipfile import BadZipFile, ZipFile

import automl


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns)


def _identity(info):
    return (os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)


def _resolve_relative_file(path):
    try:
        return os.path.realpath(path)
    except (OSError, ValueError):
        # The current directory may have disappeared, or a code object may
        # bear a synthetic filename that the filesystem cannot represent.
        return None


def _execution_file(path):
    # A temporary module, such as runpy's __main__, can be gone by the
    # time the observer sees its code object's ZIP member filename.
    try:
        os.stat(path)
    except NotADirectoryError:
        member = Path(path)
        try:
            archive = next(parent for parent in member.parents if parent.is_file())
            with ZipFile(archive) as bundle:
                bundle.getinfo(member.relative_to(archive).as_posix())
        except (BadZipFile, KeyError, OSError, StopIteration, ValueError):
            return path
        return str(archive)
    except OSError:
        pass
    return path


def _mapped_files():
    # The loader can bring in native libraries without corresponding Python
    # modules, including CUDA userspace libraries and a wheel's bundled DSOs.
    with open("/proc/self/maps", "rb") as entries:
        for line in entries:
            fields = line.rstrip(b"\n").split(maxsplit=5)
            if len(fields) != 6 or b"x" not in fields[1] or not fields[5].startswith(b"/"):
                continue
            major, minor = fields[3].split(b":")
            yield os.fsdecode(fields[5]), (int(major, 16), int(minor, 16), int(fields[4]))


class ExecutionEnvironment:
    def __init__(self, tree: Path):
        self.source = str(tree.resolve() / "src") + os.sep
        self.common = Path(automl.__file__).resolve().parent
        self._digests = {}
        self._observed = {}
        self._executed_files = set()
        self._execution_files = {}
        self._relative_files = {}
        self._changed_directory = False
        self._mapped = {}
        self._generation = 0
        self._observed_generation = -1
        sys.addaudithook(self._audit)

    def _audit(self, event, arguments):
        if event in {"import", "ctypes.dlopen"}:
            self._generation += 1
        elif event == "os.chdir":
            self._changed_directory = True
        elif event == "exec":
            path = arguments[0].co_filename
            if not path or (path.startswith("<") and path.endswith(">")):
                return
            if not os.path.isabs(path):
                location = _resolve_relative_file(path)
                if location is None:
                    return
                self._relative_files.setdefault(path, set()).add(location)
                path = location
            if path not in self._executed_files:
                self._executed_files.add(path)
                self._generation += 1

    def _module_locations(self, path):
        if os.path.isabs(path):
            return (path,)
        locations = self._relative_files.get(path)
        if locations:
            return tuple(locations)
        # A bytecode file can contain a co_filename different from __file__.
        # The current directory identifies a relative module only if it has
        # stayed fixed since the child started observing imports.
        if not self._changed_directory:
            location = _resolve_relative_file(path)
            if location is not None:
                self._relative_files[path] = {location}
                return (location,)
        return (path,)

    def _digest(self, path, *, mapped_as=None):
        # Inspect the opened file, including for a symlinked installation.
        # A disappeared or replaced mapped file cannot identify that mapping.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as contents:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise OSError(f"{path!s} is not a regular execution file")
            if mapped_as is not None and _identity(before) != mapped_as:
                raise OSError(f"{path!s} no longer identifies the mapped file")
            signature = _signature(before)
            if signature not in self._digests:
                digest = hashlib.file_digest(contents, "sha256").hexdigest()
                if _signature(os.fstat(fd)) != signature:
                    raise OSError(f"{path!s} changed while it was identified")
                self._digests[signature] = digest
            return self._digests[signature]

    def bootstrap(self):
        """Identify the active common package and running Python executable."""
        def walk_error(error):
            raise error

        files = []
        for directory, children, names in os.walk(self.common, onerror=walk_error):
            if "__pycache__" in children:
                children.remove("__pycache__")
            files.extend(Path(directory) / name for name in names)
        common = hashlib.sha256()
        relative_paths = {os.fsencode(path.relative_to(self.common).as_posix()): path for path in files}
        for name, path in sorted(relative_paths.items()):
            # Paths relative to automl and content keys give the same digest
            # for the same common package installed in another directory.
            common.update(name + b"\0" + bytes.fromhex(self._digest(path)))
        return {
            "common": {"path": str(self.common), "sha256": common.hexdigest()},
            "python": {
                "path": os.readlink("/proc/self/exe"),
                "sha256": self._digest("/proc/self/exe"),
                "cache_tag": sys.implementation.cache_tag,
                "optimization": sys.flags.optimize,
            },
            "machine": platform.machine(),
        }

    def observe(self, *, force=False):
        """Return newly observed executable files, with import and map evidence."""
        generation = self._generation
        changed = generation != self._observed_generation
        if not (force or changed):
            return []
        mapped = dict(_mapped_files())
        if not changed and mapped == self._mapped:
            return []
        self._mapped = mapped
        modules = {}
        archives = set()
        for name, module in tuple(sys.modules.items()):
            if not isinstance(module, ModuleType):
                continue
            fields = vars(module)
            loader = fields.get("__loader__")
            path = fields.get("__file__")
            if not isinstance(path, str):
                continue
            locations = self._module_locations(path)
            if isinstance(loader, zipimport.zipimporter):
                # The ZIP is the file on disk. Remove its virtual member
                # path from the independent exec observations.
                archives.update(locations)
                if os.path.isabs(loader.archive):
                    locations = (loader.archive,)
                elif path.startswith(loader.archive + os.sep):
                    suffix_length = len(path) - len(loader.archive)
                    locations = tuple(location[:-suffix_length] for location in locations)
            for location in locations:
                names = modules.setdefault(location, [])
                # A relative filename can have executed in multiple working
                # directories. Retain each file without guessing the alias.
                if len(locations) == 1:
                    names.append(name)
        observations = []
        paths = modules.keys() | mapped.keys()
        for path in self._executed_files - archives - paths:
            if path.startswith(self.source):
                continue
            if path not in self._execution_files:
                self._execution_files[path] = _execution_file(path)
            paths.add(self._execution_files[path])
        for path in sorted(paths):
            if path.startswith(self.source):
                # Project files in src/ already belong to the retained archive.
                continue
            imports = sorted(modules.get(path, ()))
            mapping = mapped.get(path)
            if self._observed.get(path) == (imports, mapping):
                continue
            try:
                digest = self._digest(path, mapped_as=mapping) if os.path.isabs(path) else None
            except OSError:
                # Keep the observation with explicit absence of content
                # identity when the file disappeared or cannot be read.
                digest = None
            self._observed[path] = (imports, mapping)
            observations.append({"path": path, "modules": imports, "mapped": mapping is not None, "sha256": digest})
        # Imports can happen in another thread during the file reads. Leave
        # a newer generation pending for the next recording operation.
        self._observed_generation = generation
        return observations
