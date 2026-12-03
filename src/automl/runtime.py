"""Recording and input APIs for an automl run's child process."""

from __future__ import annotations

import pickle
from threading import Lock

from .experiment.values import Error, Result

__all__ = [
    "Interrupted",
    "evaluation_input",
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
_request_lock = Lock()
_stop = False
_OMITTED = object()


def _bind(connection):
    global _connection
    _connection = connection


def _notice_stop(_signum, _frame):
    global _stop
    _stop = True


def _request(operation, **arguments):
    connection = _connection
    if connection is None:
        raise Error("invalid_request", "The runtime API requires an active run child process.")
    with _request_lock:
        try:
            connection.send((operation, arguments))
        except (pickle.PickleError, AttributeError, TypeError) as exc:
            raise Error("invalid_request", "Runtime arguments must be transferable to the writer.") from exc
        result, error = connection.recv()
    if error is not None:
        raise Error(*error)
    return result


def read(record, **fields) -> Result:
    """Read records and verified blobs through the writer."""
    return _request("read", record=record, **fields)


def link() -> dict | None:
    """Return the accepted continuation or initialization for this run."""
    return _request("link")


def evaluation_input() -> dict:
    """Return the six input fields fixed when the evaluation stage started."""
    return _request("evaluation_input")


def stop_requested() -> bool:
    return _stop


def register_version(component_name, version) -> str:
    return _request("register_version", component_name=component_name, version=version)


def record_usage(process, position, version_id, sample_id, conditions=_OMITTED) -> None:
    if conditions is _OMITTED:
        conditions = {}
    _request("record_usage", process=process, position=position, version_id=version_id,
             sample_id=sample_id, conditions=conditions)


def record_checkpoint(ordinal, progress, state, extents) -> int:
    return _request("record_checkpoint", ordinal=ordinal, progress=progress, state=state,
                    extents=extents)


def record_log(name, content) -> int:
    return _request("record_log", name=name, content=content)


def record_evaluation(ordinal, *, checkpoint_id=None) -> int:
    return _request("record_evaluation", ordinal=ordinal, checkpoint_id=checkpoint_id)


def record_measurement(evaluation_id, version_id, sample_id, value) -> None:
    _request("record_measurement", evaluation_id=evaluation_id, version_id=version_id,
             sample_id=sample_id, value=value)


def record_aggregate(evaluation_id, ordinal, value, inputs) -> None:
    _request("record_aggregate", evaluation_id=evaluation_id, ordinal=ordinal, value=value,
             inputs=inputs)


def record_evaluation_blob(evaluation_id, name, content) -> str:
    return _request("record_evaluation_blob", evaluation_id=evaluation_id, name=name,
                    content=content)
