"""Execute the accepted plan using the writer's runtime API."""

from __future__ import annotations

import ctypes
import os
import platform
import signal
import sys
from contextlib import contextmanager
from importlib.metadata import distributions
from multiprocessing.connection import Connection
from pathlib import Path

from automl import runtime

from .environment import ExecutionEnvironment


def _guard_writer(writer_pid):
    # Linux PR_SET_PDEATHSIG. Recheck the parent in case it exited before prctl.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if os.getppid() != writer_pid:
        os._exit(1)


def _visible_packages():
    packages = {}
    for distribution in distributions():
        metadata = distribution.metadata
        name = metadata.get("Name")
        version = metadata.get("Version")
        if name and version:
            packages.setdefault(name, version)
    return packages


def _check_stop():
    if runtime.stop_requested():
        raise runtime.Interrupted()


@contextmanager
def _report_stage_failure(kind):
    try:
        yield
    except Exception as exc:
        if not isinstance(exc, runtime.Interrupted) or not runtime.stop_requested():
            runtime._request("fail_stage", kind=kind, reason=str(exc))
        raise


def execute(tree: Path):
    from .source import load_component, pin_project_imports

    pin_project_imports(tree)
    environment = ExecutionEnvironment(tree)
    config = runtime._request(
        "initialize", python_implementation=platform.python_implementation(),
        python_version=platform.python_version(), packages=_visible_packages(),
        execution_environment=environment.bootstrap(),
    )
    runtime._set_environment_observer(environment.observe)
    components = {}
    for spec in config["components"]:
        _check_stop()
        cls = load_component(spec["class_name"], tree)
        components[spec["name"]] = cls(spec["settings"])
    _check_stop()

    evaluators = runtime._request("begin")
    if config["plan"] != "evaluate":
        with _report_stage_failure("train"):
            _check_stop()
            trainer = next(spec["name"] for spec in config["components"] if spec["role"] == "trainer")
            result = components[trainer].run(components)
            _check_stop()
            evaluators = runtime._request("finish_train", result=result)

    if evaluators is not None:
        with _report_stage_failure("evaluate"):
            for name in evaluators:
                _check_stop()
                runtime.call_evaluator(name, components[name].evaluate, components)
            _check_stop()
            runtime._request("finish_evaluation")


def main(connection_fd, writer_pid, live_fd):
    _guard_writer(writer_pid)
    signal.signal(signal.SIGUSR1, runtime._notice_stop)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1})

    os.set_inheritable(connection_fd, False)
    os.set_inheritable(live_fd, False)
    connection = Connection(connection_fd)
    runtime._bind(connection)

    def detach_descendant():
        connection.close()
        os.close(live_fd)
        runtime._bind(None)

    # Hold the liveness descriptor through interpreter shutdown, including
    # component exit handlers. Forked workers get neither it nor the RPC pipe.
    os.register_at_fork(after_in_child=detach_descendant)
    try:
        execute(Path.cwd())
    except runtime.Interrupted:
        if not runtime.stop_requested():
            raise
    finally:
        runtime._flush_environment()


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
