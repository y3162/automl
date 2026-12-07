"""Recording and input APIs for an automl run's child process."""

from __future__ import annotations

import pickle
from contextvars import ContextVar
from pathlib import Path
from threading import Lock

from .experiment.values import Error, Result

__all__ = [
    "Interrupted",
    "call_evaluator",
    "evaluation_input",
    "external_corpus",
    "link",
    "read",
    "record_aggregate",
    "record_checkpoint",
    "record_evaluation",
    "record_evaluation_blob",
    "record_log",
    "record_measurement",
    "record_usage",
    "register_version",
    "stop_requested",
]


class Interrupted(RuntimeError):
    """The procedure reached a safe stopping point after a stop notification."""


_connection = None
_project_root = None
_environment_observer = None
_pending_environment_files = []
_request_lock = Lock()
_MAP_OBSERVATIONS = {
    "record_checkpoint", "record_evaluation", "record_measurement", "record_aggregate",
    "record_evaluation_blob", "finish_evaluation_call",
}
_stop = False
_OMITTED = object()
_evaluation_call = ContextVar("evaluation_call", default=None)


def _bind(connection):
    global _connection, _project_root, _environment_observer
    _connection = connection
    _project_root = Path.cwd() if connection is not None else None
    _environment_observer = None
    _pending_environment_files.clear()


def _set_environment_observer(observer):
    global _environment_observer
    _environment_observer = observer


def _notice_stop(_signum, _frame):
    global _stop
    _stop = True


def _exchange(connection, operation, arguments):
    try:
        connection.send((operation, arguments))
    except (pickle.PickleError, AttributeError, TypeError) as exc:
        raise Error("invalid_request", "Runtime arguments must be transferable to the writer.") from exc
    result, error = connection.recv()
    if error is not None:
        raise Error(*error)
    return result


def _record_environment(connection, *, force=False):
    if _environment_observer is None:
        return
    _pending_environment_files.extend(_environment_observer(force=force))
    if _pending_environment_files:
        _exchange(connection, "observe_environment", {"files": _pending_environment_files})
        _pending_environment_files.clear()


def _flush_environment():
    with _request_lock:
        _record_environment(_connection, force=True)


def _request(operation, **arguments):
    connection = _connection
    if connection is None:
        raise Error("invalid_request", "The runtime API requires an active run child process.")
    with _request_lock:
        _record_environment(connection, force=operation in _MAP_OBSERVATIONS)
        return _exchange(connection, operation, arguments)


def read(record, **fields) -> Result:
    """Read records and verified blobs through the writer."""
    return _request("read", record=record, **fields)


def link() -> dict | None:
    """Return the accepted continuation or initialization for this run."""
    return _request("link")


def evaluation_input() -> dict:
    """Return the input reference fixed when the evaluation stage started."""
    return _request("evaluation_input")


def external_corpus(corpus_id: str) -> Path:
    """Return this run's installed project path for a declared corpus ID."""
    path = _request("external_corpus", corpus_id=corpus_id)
    return _project_root / path


def stop_requested() -> bool:
    return _stop


def register_version(component_name, version) -> str:
    return _request("register_version", component_name=component_name, version=version)


def record_usage(process, position, version_id, sample_id, conditions=_OMITTED) -> None:
    """Append a sample use with the conditions supplied by the method."""
    if conditions is _OMITTED:
        conditions = {}
    _request("record_usage", process=process, position=position, version_id=version_id,
             sample_id=sample_id, conditions=conditions)


def record_checkpoint(ordinal, progress, state, extents) -> int:
    """Publish state with the associated usage prefixes for this run."""
    return _request("record_checkpoint", ordinal=ordinal, progress=progress, state=state,
                    extents=extents)


def record_log(name, content) -> int:
    return _request("record_log", name=name, content=content)


def record_evaluation(ordinal, *, checkpoint_id=None) -> int:
    return _request("record_evaluation", ordinal=ordinal, checkpoint_id=checkpoint_id)


def _exception_message(error: BaseException) -> str:
    try:
        return str(error).encode("utf-8", "backslashreplace").decode("utf-8")
    except BaseException:
        return "<exception message unavailable>"


def call_evaluator(component_name, procedure, /, *args, **kwargs):
    """Call an evaluation procedure with durable start and outcome records."""
    call_id = _request("start_evaluation_call", component_name=component_name)
    token = _evaluation_call.set(call_id)
    try:
        result = procedure(*args, **kwargs)
    except BaseException as error:
        kind = type(error)
        _request("finish_evaluation_call", evaluation_call_id=call_id,
                 exception_type=f"{kind.__module__}.{kind.__qualname__}",
                 exception_message=_exception_message(error))
        raise
    else:
        _request("finish_evaluation_call", evaluation_call_id=call_id)
        return result
    finally:
        _evaluation_call.reset(token)


def record_measurement(evaluation_id, version_id, sample_id, value) -> None:
    _request("record_measurement", evaluation_id=evaluation_id, version_id=version_id,
             sample_id=sample_id, value=value, evaluation_call_id=_evaluation_call.get())


def record_aggregate(evaluation_id, ordinal, value, inputs) -> None:
    """Register a value and the referenced measurements' evaluation, version and sample IDs."""
    _request("record_aggregate", evaluation_id=evaluation_id, ordinal=ordinal, value=value,
             inputs=inputs, evaluation_call_id=_evaluation_call.get())


def record_evaluation_blob(evaluation_id, name, content) -> str:
    return _request("record_evaluation_blob", evaluation_id=evaluation_id, name=name,
                    content=content, evaluation_call_id=_evaluation_call.get())
