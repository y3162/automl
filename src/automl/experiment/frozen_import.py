"""Import a foreign checkpoint's project modules in their own source namespace."""

import builtins
import importlib
import importlib.abc
import importlib.util
import sys
from pathlib import Path
from threading import Lock
from types import ModuleType


_install_lock = Lock()


class FrozenProject(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, tree, identity):
        self.prefix = "_automl_source_" + identity
        self.roots = [tree / "src", tree]
        self.packages = {p.name if p.is_dir() else p.stem for root in self.roots if root.is_dir()
                         for p in root.iterdir() if p.is_dir() or p.suffix == ".py"}
        self.importlib = ModuleType("importlib")
        self.importlib.__getattr__ = lambda name: getattr(importlib, name)
        self.importlib.import_module = self._import_module

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(self.prefix + "."):
            return None
        relative = Path(*fullname.split(".")[1:])
        for root in self.roots:
            entry = root / relative
            if entry.is_dir():
                spec = importlib.util.spec_from_loader(fullname, self, is_package=True)
                spec.origin = str(entry / "__init__.py")
                spec.submodule_search_locations = [str(entry)]
                return spec
            if entry.with_suffix(".py").is_file():
                spec = importlib.util.spec_from_loader(fullname, self)
                spec.origin = str(entry.with_suffix(".py"))
                return spec
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        path = Path(module.__spec__.origin)
        module.__file__ = str(path)
        if path.is_file():
            module.__dict__["__builtins__"] = {**vars(builtins), "__import__": self._import}
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)

    def _import_module(self, name, package=None):
        if name.startswith(".") and package:
            name = importlib.util.resolve_name(name, package)
        if name.split(".")[0] in self.packages:
            name = self.prefix + "." + name
        return importlib.import_module(name)

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name == "importlib":
            builtins.__import__(name, globals, locals, fromlist, level)
            return self.importlib
        if not level and name.split(".")[0] in self.packages:
            qualified = self.prefix + "." + name
            imported = builtins.__import__(qualified, globals, locals, fromlist or ("__name__",))
            return imported if fromlist else sys.modules[self.prefix + "." + name.split(".")[0]]
        return builtins.__import__(name, globals, locals, fromlist, level)


def implementation(tree, source_id, reference):
    prefix = "_automl_source_" + source_id
    with _install_lock:
        if prefix not in sys.modules:
            finder = FrozenProject(tree, source_id)
            package = ModuleType(prefix)
            package.__path__ = [str(p) for p in finder.roots]
            sys.meta_path.insert(0, finder)
            sys.modules[prefix] = package
    module, _, name = reference.rpartition(".")
    return getattr(importlib.import_module(f"{prefix}.{module}"), name)
