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

import automl


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns)


def _identity(info):
    return (os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)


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
        self._mapped = {}
        self._generation = 0
        self._observed_generation = -1
        sys.addaudithook(self._audit)

    def _audit(self, event, arguments):
        if event in {"import", "ctypes.dlopen"}:
            self._generation += 1
        elif event == "exec":
            path = arguments[0].co_filename
            if os.path.isabs(path) and path not in self._executed_files:
                self._executed_files.add(path)
                self._generation += 1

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
            if isinstance(loader, zipimport.zipimporter):
                archives.add(path)
                path = loader.archive
            if isinstance(path, str) and os.path.isabs(path):
                modules.setdefault(path, []).append(name)
        observations = []
        paths = modules.keys() | mapped.keys() | (self._executed_files - archives)
        for path in sorted(paths):
            if path.startswith(self.source):
                # Project files in src/ already belong to the retained archive.
                continue
            imports = sorted(modules.get(path, ()))
            mapping = mapped.get(path)
            if self._observed.get(path) == (imports, mapping):
                continue
            try:
                digest = self._digest(path, mapped_as=mapping)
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
