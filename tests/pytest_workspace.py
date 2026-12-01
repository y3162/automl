"""Set test paths before pytest opens capture files or loads optional plugins."""

import importlib
import os
import sys
import tempfile
from pathlib import Path

import pytest


mock = Path(__file__).resolve().parents[1] / "data/mock"
work = mock / "work"
work.mkdir(parents=True, exist_ok=True)
# Keep ownership until interpreter shutdown, including library atexit handlers.
session = tempfile.TemporaryDirectory(dir=work, prefix="pytest-")
root = Path(session.name)
tmp = root / "tmp"
tmp.mkdir()
test_user_directory = root / "user"
test_user_directory.mkdir()
cache = root / "cache"
sys.dont_write_bytecode = True
tempfile.tempdir = str(tmp)
os.environ.update({
    "PYTHONDONTWRITEBYTECODE": "1",
    # Lhotse calls Path.home() when imported, independently of XDG settings.
    "HOME": str(test_user_directory),
    "JOBLIB_MULTIPROCESSING": "0",
    "TMPDIR": str(tmp),
    "TMP": str(tmp),
    "TEMP": str(tmp),
    "PYTEST_DEBUG_TEMPROOT": str(tmp),
    "XDG_CACHE_HOME": str(cache),
    "XDG_CONFIG_HOME": str(root / "config"),
    "MPLCONFIGDIR": str(cache / "matplotlib"),
    "NUMBA_CACHE_DIR": str(cache / "numba"),
    "HF_HOME": str(cache / "huggingface"),
    "TORCH_HOME": str(cache / "torch"),
    # Inductor may pre-fork an idle compiler during import. A child that
    # outlives pytest could otherwise open files after this session is removed.
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "TRITON_CACHE_DIR": str(cache / "triton"),
    "CUDA_CACHE_PATH": str(cache / "cuda"),
    "MLFLOW_DISABLE_TELEMETRY": "true",
    "MLFLOW_TRACKING_URI": f"sqlite:///{root}/tracking.db",
})
# Tests explicitly select their own stores, even in an operator's shell.
os.environ.pop("AUTOML_STORE", None)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    base = config.getoption("basetemp")
    if base is None:
        return
    parent = Path(base).resolve()
    if not parent.is_relative_to(mock):
        raise pytest.UsageError("--basetemp must be under data/mock")
    # Pytest recursively deletes an existing basetemp. Two invocations may use
    # the same parent; give each a child which it alone owns and may delete.
    parent.mkdir(parents=True, exist_ok=True)
    private = tempfile.TemporaryDirectory(dir=parent, prefix="pytest-")
    config.add_cleanup(private.cleanup)
    config.option.basetemp = str(Path(private.name) / "cases")


if __name__ == "__main__":
    # The same isolation applies while make test checks all three environments.
    packages = sys.argv[1:]
    if packages and packages[0] == "--cpu-torch":
        torch = importlib.import_module("torch")
        if torch.version.cuda is not None or torch.version.hip is not None:
            raise SystemExit("The CPU test profile requires a CPU build of PyTorch")
        packages = packages[1:]
    for package in packages:
        importlib.import_module(package)
