"""Record child requests and supervise one detached execution."""

import fcntl
import io
from multiprocessing.connection import Connection
import os
import pickle
from selectors import DefaultSelector, EVENT_READ
import signal
import socket
import struct
import subprocess
import sys
import termios
from threading import Thread
import time
import traceback

from . import facts, measurement, records
from .acceptance import accepted_evaluation_input
from .database import Database
from .lifecycle import (
    _WRITER_READY,
    captured_logs,
    finalize,
    launch_workspace,
    liveness_identity,
    open_workspace,
)
from .source import extract_source, install_external_corpora, process_command, process_environment
from .transitions import handle_transition, require_active_stage
from .values import Error, Result, invalid, json_text, stored_json

_POLL = 0.05
_STOP_GRACE = 2.0
_PIPE_CHUNK = 65536
_APPEND = {
    "register_version": facts.register_version,
    "record_usage": facts.record_usage,
    "record_checkpoint": facts.record_checkpoint,
    "record_log": facts.record_log,
    "record_evaluation": measurement.record_evaluation,
    "record_evaluation_blob": measurement.record_evaluation_blob,
}
_MEASUREMENT = {
    "start_evaluation_call": measurement.start_evaluation_call,
    "finish_evaluation_call": measurement.finish_evaluation_call,
    "record_measurement": measurement.record_measurement,
    "record_aggregate": measurement.record_aggregate,
}
_TRANSITIONS = frozenset({
    "initialize", "observe_environment", "begin", "finish_train", "finish_evaluation", "fail_stage", "link",
    "evaluation_input",
})


def _dispatch(database, run_id, accepted_input, operation, kwargs):
    with database.transaction(write=operation not in {"read", "link", "evaluation_input", "external_corpus"}) as db:
        if operation == "read":
            arguments = records.normalize_read(**kwargs)
            payload = records.read_payload(db, arguments)
            return Result(payload, records.result_blobs(database, db, arguments, payload))
        if operation == "external_corpus":
            return records.external_corpus_path(db, run_id, **kwargs)
        if operation in _TRANSITIONS:
            return handle_transition(database, db, run_id, operation, kwargs, accepted_input)
        if operation in _MEASUREMENT:
            return _MEASUREMENT[operation](db, run_id, **kwargs)
        if operation in _APPEND:
            stage = require_active_stage(db, run_id)
            if operation == "record_checkpoint" and stage != "train":
                raise invalid("Checkpoints can only be recorded during training.")
            if operation == "record_log" and "reserved" in kwargs:
                raise invalid("Reserved log names are written only by the writer.")
            return _APPEND[operation](database, db, run_id, **kwargs)
        raise invalid("The writer received an unknown child operation.")


class _RequestDecoder(pickle.Unpickler):
    def find_class(self, module, name):
        # The wire format uses only primitive values. Even a child that
        # writes directly to the connection cannot construct writer objects.
        raise pickle.UnpicklingError("The child request contains a non-primitive value.")


def _serve(connection, database, run_id, accepted_input):
    while True:
        try:
            message = connection.recv_bytes()
        except (OSError, EOFError):
            return
        try:
            operation, kwargs = _RequestDecoder(io.BytesIO(message)).load()
            if not isinstance(operation, str) or not isinstance(kwargs, dict):
                raise invalid("The writer received a malformed child operation.")
            result = _dispatch(database, run_id, accepted_input, operation, kwargs)
            response = (result, None)
        except Error as error:
            response = (None, (error.code, error.detail))
        except (pickle.UnpicklingError, EOFError, ValueError, TypeError, OverflowError):
            response = (None, ("invalid_request", "The writer received invalid child arguments."))
        except Exception:
            traceback.print_exc()
            response = (None, ("invalid_store", "The writer could not complete the child operation."))
        try:
            connection.send(response)
        except (OSError, EOFError):
            return


def _accepted_run(database, run_id, request_id, launch_id):
    database.wait_for_bootstrap()
    # The acceptance transaction may still be open. Synchronize with it before
    # looking up the receipt, including when the starting process disappeared.
    with database.transaction(write=True) as db:
        receipt = db.execute(
            "SELECT arguments, result FROM requests WHERE request_id=? AND operation='start'",
            (request_id,),
        ).fetchone()
        if receipt is None or stored_json(receipt["result"], "start result") != {"run_id": run_id}:
            return None
        run = db.execute(
            """SELECT * FROM runs
               WHERE id=? AND launch_id=? AND start_request_id=? AND state='accepted'""",
            (run_id, launch_id, request_id),
        ).fetchone()
        if run is None:
            return None
        accepted_input = accepted_evaluation_input(stored_json(receipt["arguments"], "start arguments"))
        source_digest = run["source_digest"] if run["stop_request_id"] is None else None
        return source_digest, accepted_input


def _drain_pipes(selector, delay):
    for key, _ in selector.select(delay):
        try:
            data = os.read(key.fd, _PIPE_CHUNK)
        except BlockingIOError:
            continue
        if data:
            key.data.write(data)
            key.data.flush()
        else:
            selector.unregister(key.fileobj)


def _drain_after_exit(selector):
    for key in selector.get_map().values():
        queued = fcntl.ioctl(key.fd, termios.FIONREAD, struct.pack("i", 0))
        remaining, = struct.unpack("i", queued)
        while remaining:
            data = os.read(key.fd, min(remaining, _PIPE_CHUNK))
            if not data:
                break
            key.data.write(data)
            remaining -= len(data)


def _stop_pending(database, run_id):
    with database.transaction() as db:
        row = db.execute("SELECT stop_request_id FROM runs WHERE id=?", (run_id,)).fetchone()
        return row["stop_request_id"] is not None


def _watch_child(process, database, run_id, directory_fd):
    def create_capture(name, flags):
        return os.open(name, flags | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)

    with (
        DefaultSelector() as selector,
        open("stdout", "wb", opener=create_capture) as stdout,
        open("stderr", "wb", opener=create_capture) as stderr,
    ):
        for pipe, capture in ((process.stdout, stdout), (process.stderr, stderr)):
            os.set_blocking(pipe.fileno(), False)
            selector.register(pipe, EVENT_READ, capture)
        stop_deadline = None
        check_at = 0
        while process.poll() is None:
            current = time.monotonic()
            if stop_deadline is not None:
                if current >= stop_deadline:
                    process.kill()
            elif current >= check_at:
                if _stop_pending(database, run_id):
                    process.send_signal(signal.SIGUSR1)
                    stop_deadline = time.monotonic() + _STOP_GRACE
                check_at = current + _POLL
            _drain_pipes(selector, _POLL)

        # The child has closed its streams. Collect any bytes still buffered
        # in the pipes without waiting on descendants that inherited a stream.
        _drain_after_exit(selector)


def _run_child(database, run_id, workspace, directory_fd, live, accepted_input):
    tree = workspace / "project"
    process = None
    parent, child = socket.socketpair()
    with parent, child:
        try:
            # Starting the child and a concurrent stop are ordered by this
            # transaction. The shared liveness lock is passed during spawn,
            # before the process can outlive its writer.
            with database.transaction(write=True) as db:
                run = db.execute(
                    "SELECT state, stop_request_id FROM runs WHERE id=? AND launch_id=?", (run_id, workspace.name),
                ).fetchone()
                if run is None or run["state"] != "accepted" or run["stop_request_id"] is not None:
                    return None
                mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
                try:
                    process = subprocess.Popen(
                        process_command("automl.experiment.child", child.fileno(), os.getpid(), live.fileno()),
                        cwd=tree, env=process_environment(tree), stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        pass_fds=(child.fileno(), live.fileno()),
                    )
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                db.execute("UPDATE runs SET state='running' WHERE id=?", (run_id,))
            child.close()

            with Connection(os.dup(parent.fileno())) as connection:
                thread = Thread(target=_serve, args=(connection, database, run_id, accepted_input))
                thread.start()
                try:
                    _watch_child(process, database, run_id, directory_fd)
                finally:
                    parent.shutdown(socket.SHUT_RDWR)
                    thread.join()
            return process.returncode
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()
                process.stdout.close()
                process.stderr.close()


def _execute(database, run_id, launch, workspace, directory_fd, live):
    try:
        accepted = _accepted_run(database, run_id, launch["request_id"], workspace.name)
    except Error as error:
        if error.code == "not_found":
            return  # The initial acceptance rolled back.
        raise
    if accepted is None:
        return

    returncode = None
    source_digest, accepted_input = accepted
    if source_digest is not None:
        try:
            tree = workspace / "project"
            # The accepted run permanently retains its source. Reading that
            # blob needs no transaction while unrelated writers commit.
            archive = database.read_blob(source_digest)
            extract_source(archive, tree)
            install_external_corpora(tree, launch["external_corpora"])
            returncode = _run_child(database, run_id, workspace, directory_fd, live, accepted_input)
        except Exception:
            traceback.print_exc()
    with database.transaction(write=True) as db:
        finalize(
            database, db, run_id, workspace.name,
            returncode=returncode, logs=captured_logs(directory_fd),
        )
        # The terminal work directory is removable as soon as the transaction
        # commits, even on filesystems that keep placeholders for open files.
        sys.stderr.flush()
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stderr.fileno())
        live.close()


def main(store_dir, run_id, launch_id, ready_fd):
    database = Database(store_dir)
    workspace = launch_workspace(database.root, run_id, launch_id)
    with open_workspace(workspace) as directory_fd:
        def open_local(name, flags):
            return os.open(name, flags | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)

        with open("launch.json", encoding="utf-8", opener=open_local) as source:
            launch = stored_json(source.read(), "writer launch")
        with open("writer.json", "x+b", opener=open_local) as live:
            fcntl.flock(live, fcntl.LOCK_EX)
            mark = liveness_identity(database.root, run_id, launch_id, directory_fd, live)
            live.write(json_text({**mark, "pid": os.getpid()}).encode("ascii"))
            live.flush()
            os.fsync(live.fileno())
            os.fsync(directory_fd)
            try:
                os.write(ready_fd, _WRITER_READY)
            finally:
                os.close(ready_fd)
            _execute(database, run_id, launch, workspace, directory_fd, live)


if __name__ == "__main__":
    store_dir, run_id, launch_id, ready_fd = sys.argv[1:]
    main(store_dir, int(run_id), launch_id, int(ready_fd))
