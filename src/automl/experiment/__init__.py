"""Local machine-learning experiments and their recorded facts."""

__all__ = ["Store", "Error", "Result", "load_start_config"]


def __getattr__(name):
    if name == "Store":
        from .public import Store
        return Store
    if name in {"Error", "Result"}:
        from . import values
        return getattr(values, name)
    if name == "load_start_config":
        from .config import load_start_config
        return load_start_config
    # Existing projects can still import the pre-Store Python interfaces explicitly.
    if name == "Experiment":
        from .api import Experiment
        return Experiment
    if name == "Components":
        from .config import Components
        return Components
    if name == "ExperimentError":
        from .errors import ExperimentError
        return ExperimentError
    if name in {"Interrupted", "RunContext"}:
        from . import runtime
        return getattr(runtime, name)
    raise AttributeError(name)
