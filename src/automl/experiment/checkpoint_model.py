"""Evaluate a foreign checkpoint's model in its own import environment."""

from __future__ import annotations

import builtins
import inspect
import io
import marshal
import socket
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Lock

import numpy as np

from automl.model import Model


class _UnsupportedValue(TypeError):
    pass


def _pack(value):
    """Only send values. Never send a Python class, reducer or module reference."""
    if value is None or type(value) in (bool, int, float, complex, str, bytes):
        return value
    if type(value) is list:
        return [_pack(item) for item in value]
    if type(value) is tuple:
        return ("tuple", [_pack(item) for item in value])
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: _pack(item) for key, item in value.items()}
    if type(value) is np.ndarray or isinstance(value, np.generic):
        if not value.dtype.hasobject:
            buffer = io.BytesIO()
            np.save(buffer, value, allow_pickle=False)
            return ("array" if type(value) is np.ndarray else "scalar", buffer.getvalue())
    raise _UnsupportedValue(f"Cannot transfer {type(value).__name__} across saved-model processes")


def _unpack(value):
    if type(value) is list:
        return [_unpack(item) for item in value]
    if type(value) is dict:
        return {key: _unpack(item) for key, item in value.items()}
    if type(value) is tuple:
        kind, payload = value
        if kind == "tuple":
            return tuple(_unpack(item) for item in payload)
        array = np.load(io.BytesIO(payload), allow_pickle=False)
        return array if kind == "array" else array[()]
    return value


def _immutable(value):
    if type(value) is tuple:
        return all(_immutable(item) for item in value)
    return (value is None or type(value) in (bool, int, float, complex, str, bytes)
            or isinstance(value, (np.number, np.bool_, np.str_, np.bytes_)))


def _restore(tree, root, definitions, states, independent=None):
    from automl.experiment.config import load_implementation

    models = {}
    for name, state in states.items():
        spec = definitions[name]
        if spec is None:
            if independent is None or name not in independent:
                raise ValueError(f"Missing reconstruction definition for model {name!r}")
            models[name] = independent[name]
            continue
        cls = load_implementation(spec["implementation"])
        if tree is not None:
            module = sys.modules[spec["implementation"].rpartition(".")[0]]
            for origin in (getattr(module, "__file__", None), inspect.getfile(cls)):
                if not origin or not Path(origin).resolve().is_relative_to(tree):
                    raise ImportError(f"{spec['implementation']} is absent from the saved project source")
        model = cls.build(deepcopy(spec["settings"]), root=Path(root), mode="restore", state=state)
        if bind := getattr(model, "_bind_model_implementation", None):
            bind(spec["implementation"])
        models[name] = model
    return models


def _call_model(model, attr, args, kwargs):
    try:
        result = getattr(model, attr)(*args, **kwargs)
    except ImportError:
        raise
    except Exception as exc:
        # Evaluators can retry or exclude a sample after an application error.
        return "raised", (type(exc).__module__, type(exc).__name__, str(exc))
    return ("self", None) if result is model else ("value", result)


def _serve(channel):
    models = {}
    while True:
        try:
            message = channel.recv_bytes()
        except EOFError:
            return
        try:
            operation, name, attr, args, kwargs = _unpack(marshal.loads(message))
            kind, result = "value", None
            if operation == "restore":
                models = _restore(Path.cwd(), *args)
                result = {name: callable(model) for name, model in models.items()}
            elif operation == "set":
                setattr(models[name], attr, args[0])
            elif operation == "get":
                try:
                    value = getattr(models[name], attr)
                except AttributeError as exc:
                    if inspect.getattr_static(models[name], attr, None) is not None:
                        raise
                    channel.send_bytes(marshal.dumps(("absent", str(exc))))
                    continue
                if inspect.isroutine(value):
                    kind = "method"
                elif _immutable(value):
                    result = value
                else:
                    raise _UnsupportedValue(f"Cannot share attribute {name}.{attr} ({type(value).__name__}) "
                                            "across saved-model processes")
            elif operation == "call":
                kind, result = _call_model(models[name], attr, args, kwargs)
            else:
                raise ValueError(f"Unknown saved-model operation: {operation}")
            reply = kind, _pack(result)
        except Exception as exc:
            reply = "error", f"{type(exc).__name__}: {exc}"
        channel.send_bytes(marshal.dumps(reply))


class _Session:
    def __init__(self, channel, source_id):
        self.channel = channel
        self.source_id = source_id
        self.lock = Lock()
        self.failure = None

    def request(self, operation, name, attr, args=(), kwargs=None):
        with self.lock:
            if self.failure is not None:
                raise self.failure
            try:
                message = _pack((operation, name, attr, args, kwargs or {}))
                self.channel.send_bytes(marshal.dumps(message))
                kind, payload = marshal.loads(self.channel.recv_bytes())
                if kind == "error":
                    raise RuntimeError(payload)
                if kind == "absent":
                    raise AttributeError(payload)
                value = _unpack(payload)
            except AttributeError:
                raise
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
                self.failure = RuntimeError(f"Saved model from {self.source_id} ({name}.{attr}): {reason}")
                raise self.failure from exc
        if kind == "raised":
            module, cls, message = value
            error = getattr(builtins, cls, None) if module == "builtins" else None
            if isinstance(error, type) and issubclass(error, Exception):
                try:
                    application_error = error(message)
                except TypeError:  # Some exceptions need structured constructor arguments.
                    application_error = RuntimeError(f"{cls}: {message}")
                raise application_error
            raise RuntimeError(f"{module}.{cls}: {message}")
        return kind, value


@Model.register
class _SavedModel:
    """Keep isinstance(model, Model) without inheriting caller-side implementations."""

    __slots__ = ("_session", "_name")

    def __init__(self, session, name):
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_name", name)

    def _call(self, attr, *args, **kwargs):
        kind, value = self._session.request("call", self._name, attr, args, kwargs)
        return self if kind == "self" else value

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        kind, value = self._session.request("get", self._name, attr)
        return partial(self._call, attr) if kind == "method" else value

    def __setattr__(self, attr, value):
        self._session.request("set", self._name, attr, (value,))


class _CallableSavedModel(_SavedModel):
    __slots__ = ()

    def __call__(self, *args, **kwargs):
        return self._call("__call__", *args, **kwargs)


@contextmanager
def restored_models(tree, source_id, definitions, states, *, root, store):
    from automl.experiment.replay import process_environment, verify_source_tree

    parent, child = socket.socketpair()
    with parent, child:
        command = [sys.executable, "-S", "-P", str(Path(__file__).resolve()), str(child.fileno())]
        process = subprocess.Popen(command, cwd=tree, env=process_environment(tree, root=store),
                                   pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL)
        child.close()
        try:
            with Connection(parent.detach()) as channel:
                session = _Session(channel, source_id)
                _, callable_models = session.request("restore", "models", "build",
                                                     (str(root.resolve()), definitions, states))
                yield {name: (_CallableSavedModel if is_callable else _SavedModel)(session, name)
                       for name, is_callable in callable_models.items()}
                if session.failure is not None:
                    raise session.failure
        finally:
            # Closing the channel also releases a child waiting on its next request.
            try:
                status = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError(f"Saved model process for {source_id} did not exit")
            verify_source_tree(store, source_id, tree)
        if status:
            raise RuntimeError(f"Saved model process for {source_id} exited with status {status}")


def checkpoint_model_input(store, db, run, target, component_specs):
    """Resolve the concrete checkpoint and the Model definitions selected for it."""
    from . import replay

    item = store.artifacts.get(db, target["checkpoint_id"])
    producer = store.run(db, item["run_id"])
    replay.require_source_execution(producer)
    names = item["details"].get("model_names", ["model"])
    source_id = run.get("source_id")
    selection = target.get("model_components")
    if target.get("input_checkpoint_artifact") and run.get("current_source"):
        selection = {name: name for name in names}
    if selection is not None:
        if set(selection) != set(names):
            raise ValueError("model_components must select a definition for every checkpoint model")
        definitions = {name: component_specs[selection[name]] for name in names}
    elif target.get("models"):
        definitions = target["model_definitions"]
    else:
        source_id = producer.get("source_id")
        config = producer["config"]
        if not source_id and producer["id"] != run["id"]:
            raise ValueError("Checkpoint has no recorded model source. Select model_components explicitly.")
        if source_id:
            _, config = replay.accepted_replay(store.root, producer)
        definitions = {name: config["components"][name] for name in names}
    if set(definitions) != set(names):
        raise ValueError("Checkpoint states and selected model names differ")
    resolved = {"model_definitions": definitions, "model_source_id": source_id, "source_run": producer["id"]}
    for field in ("progress", "metric"):
        if target.get(field) is None:
            resolved[field] = item["details"].get(field)
    return item, resolved


def evaluation_checkpoint(store, db, run, checkpoint, copy_id=None):
    """Read the concrete input shared by checkpoint measurement and verification."""
    from automl.dataset.usage import validate_commit

    if copy_id:
        copied, original = store.artifacts.checkpoint_input(db, run)
        if copied["id"] != copy_id or original["id"] != checkpoint:
            raise ValueError("Recorded evaluation uses a different accepted checkpoint input")
    else:
        original = store.artifacts.get(db, checkpoint)
        validate_commit(db, original["run_id"], checkpoint, original["details"])
    return store.artifacts.read(db, copy_id or checkpoint, "states")


@contextmanager
def evaluation_models(snapshot, definitions, *, source_id, root, store, local_tree=None, independent=None,
                      identities=None):
    """Decode one verified envelope, then exercise the selected model restore path."""
    from . import replay
    from .errors import ExperimentError
    from .state import decode_states, json_bytes

    if snapshot is None:
        yield {}
        return
    states = decode_states(snapshot)["models"]
    if set(states) != set(definitions):
        raise ValueError("State envelope has different model names")
    if source_id is None or (local_tree is not None and replay.source_id_for_tree(store, local_tree) == source_id):
        restored = nullcontext(_restore(None, root, definitions, states, independent))
    else:
        tree = replay.restore_source(store, source_id)
        restored = restored_models(tree, source_id, definitions, states, root=root, store=store)
    with restored as models:
        for name, identity in (identities or {}).items():
            if identity is not None and json_bytes(models[name].model_identity()) != json_bytes(identity):
                raise ExperimentError("invalid_request", "Restored Model identity disagrees with the declared input",
                                      component=name)
        yield models


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as connection:
        _serve(connection)
