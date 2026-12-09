"""Supervise one detached execution and dispatch its Store requests."""

from contextlib import ExitStack
from dataclasses import dataclass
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
from tempfile import NamedTemporaryFile
import termios
from threading import Thread
import time
import traceback

from . import facts, launch_diagnostics, measurement, records
from .acceptance import accepted_evaluation_input
from .database import (
    RUN_CONTROL_VERSION,
    BlobPreparationNeeded,
    Database,
    PreparedBlob,
    PreparedBlobChanged,
    PublicationError,
    _is_busy,
)
from .lifecycle import (
    _WRITER_READY,
    captured_logs,
    empty_child_logs,
    finalize,
    identify_logs,
    launch_workspace,
    liveness_identity,
    open_workspace,
)
from .manager import UnavailableError
from .source import extract_source, install_external_corpora, process_command, process_environment
from .transitions import handle_transition, require_active_stage
from .values import Error, Result, digest_bytes, invalid, json_text, stored_json

_POLL = 0.05
_STOP_GRACE = 2.0
_PIPE_CHUNK = 65536
_APPEND = {
    "record_usage": facts.record_usage,
    "record_checkpoint": facts.record_checkpoint,
    "record_log": facts.record_log,
    "record_evaluation": measurement.record_evaluation,
    "record_evaluation_blob": measurement.record_evaluation_blob,
}
_BLOB_ARGUMENTS = {
    "record_checkpoint": ("state", "Checkpoint state"),
    "record_log": ("content", "Log content"),
    "record_evaluation_blob": ("content", "Blob content"),
}
_EVALUATION_INPUT_OPERATIONS = frozenset({"begin", "finish_train", "record_evaluation"})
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
# These operations match a durable record by its identity and content on
# retry. The child sends them serially, so its stage and evaluator call
# cannot advance before it receives the result.
_REPLAYABLE = frozenset({
    "read", "link", "evaluation_input", "external_corpus", "register_version",
    *_APPEND, "record_measurement", "record_aggregate",
})


@dataclass(frozen=True)
class _AcceptedLaunch:
    run_id: int
    launch_id: str
    database_identity: tuple[int, int]
    project_id: str

    def same_store(self, db):
        return db.database_identity == self.database_identity and db.project_id == self.project_id

    def read(self, db):
        if not self.same_store(db):
            return None
        return db.execute(
            "SELECT state, stop_request_id FROM runs WHERE id=? AND launch_id=?", (self.run_id, self.launch_id),
        ).fetchone()

    def require_running(self, db):
        run = self.read(db)
        if run is None or run["state"] != "running":
            raise invalid("The child no longer belongs to an active launch in this Store.")


def _dispatch(database, launch, accepted_input, operation, kwargs):
    if "observed_blobs" in kwargs:
        raise invalid("Blob observations are made by the writer.")
    if operation == "read":
        arguments = records.normalize_read(**kwargs)

        def read(observed_reads):
            with database.observe(recover=True) as db:
                launch.require_running(db)
                payload = records.read_payload(db, arguments)
                blobs = records.result_blobs(database, db, arguments, payload, observed_reads=observed_reads)
                return Result(payload, blobs)

        return database.retry_blob_read(read)
    if operation == "register_version":
        return _register_version(database, launch, **kwargs)

    if operation in _BLOB_ARGUMENTS:
        field, label = _BLOB_ARGUMENTS[operation]
        if field not in kwargs:
            raise invalid(f"{label} is required.")
        content = kwargs[field]
        digest = digest_bytes(content, label)

        def append(db, prepared, observed):
            arguments = {**kwargs, field: prepared[digest], "observed_blobs": observed}
            return _dispatch_transaction(database, db, launch, accepted_input, operation, arguments)

        return _write_blob_records(database, {digest: content}, append)

    if operation in _EVALUATION_INPUT_OPERATIONS:
        def check_input(db, _prepared, observed):
            return _dispatch_transaction(
                database, db, launch, accepted_input, operation, kwargs, observed_blobs=observed,
            )

        return _write_blob_records(database, {}, check_input)

    transaction = (database.observe(recover=True) if operation in {"link", "evaluation_input", "external_corpus"}
                   else database.transaction(write=True))
    with transaction as db:
        return _dispatch_transaction(database, db, launch, accepted_input, operation, kwargs)


def _retry_manager(action, *, replayable=False):
    """Reopen after transport loss, replaying only when the outcome is safe."""
    try:
        return action()
    except Error as error:
        if not isinstance(error.__cause__, UnavailableError):
            raise
        if isinstance(error, PublicationError) and not replayable:
            raise
    return action()


def _dispatch_transaction(database, db, launch, accepted_input, operation, kwargs, *, observed_blobs=None):
    launch.require_running(db)
    run_id = launch.run_id
    if operation == "external_corpus":
        return records.external_corpus_path(db, run_id, **kwargs)
    if operation in _TRANSITIONS:
        return handle_transition(
            database, db, run_id, operation, kwargs, accepted_input, observed_blobs=observed_blobs,
        )
    if operation in _MEASUREMENT:
        return _MEASUREMENT[operation](db, run_id, **kwargs)
    if operation in _APPEND:
        stage = require_active_stage(db, run_id)
        if operation == "record_checkpoint" and stage != "train":
            raise invalid("Checkpoints can only be recorded during training.")
        if operation == "record_log" and "reserved" in kwargs:
            raise invalid("Reserved log names are written only by the writer.")
        if operation == "record_evaluation":
            kwargs = {**kwargs, "observed_blobs": observed_blobs}
        return _APPEND[operation](database, db, run_id, **kwargs)
    raise invalid("The writer received an unknown child operation.")


def _write_blob_records(database, contents, write):
    """Keep data preparation and content checks outside the write transaction."""
    prepared = {digest: PreparedBlob(None, digest) for digest in contents}
    observed = {}
    with ExitStack() as staging:
        while True:
            try:
                with database.transaction(write=True) as db:
                    result = write(db, prepared, observed)
                    # If cleanup fails, the records must still be rolled back.
                    staging.close()
                    return result
            except BlobPreparationNeeded as error:
                for digest in error.digests:
                    prepared[digest] = staging.enter_context(database.prepare_blob(contents[digest], digest=digest))
            except PreparedBlobChanged as error:
                for digest in error.digests:
                    observed[digest] = database.observe_blob(digest)
            except launch_diagnostics.PrepareTraceback as request:
                request.prepare(database, staging)
            except launch_diagnostics.TracebackTransactionAborted:
                continue


def _register_version(database, launch, component_name, version):
    run_id = launch.run_id
    payload, contents = facts._version(version)

    def register(db, prepared, observed):
        launch.require_running(db)
        require_active_stage(db, run_id)

        def publish():
            # A byte version can need many new files. Stage them together.
            unstaged, unobserved = [], []
            for digest, blob in prepared.items():
                if blob.path is not None or digest in observed:
                    continue
                if database.retained(db, digest):
                    unobserved.append(digest)
                else:
                    unstaged.append(digest)
            if unstaged:
                raise BlobPreparationNeeded(unstaged)
            if unobserved:
                raise PreparedBlobChanged(*unobserved)
            for blob in prepared.values():
                database.put_blob(db, blob, observed_blobs=observed)

        def verify_reused():
            missing = [digest for digest in contents if digest not in observed]
            if missing:
                raise PreparedBlobChanged(*missing)
            for digest in contents:
                database.require_blob(db, digest, observed_blobs=observed)

        return facts.register_prepared_version(
            db, run_id, component_name, payload, publish, verify_reused=verify_reused,
        )

    return _write_blob_records(database, contents, register)


class _RequestDecoder(pickle.Unpickler):
    def find_class(self, module, name):
        # The wire format uses only primitive values. Even a child that
        # writes directly to the connection cannot construct writer objects.
        raise pickle.UnpicklingError("The child request contains a non-primitive value.")


def _serve(connection, database, launch, accepted_input):
    while True:
        try:
            message = connection.recv_bytes()
        except (OSError, EOFError):
            return
        try:
            operation, kwargs = _RequestDecoder(io.BytesIO(message)).load()
            if not isinstance(operation, str) or not isinstance(kwargs, dict):
                raise invalid("The writer received a malformed child operation.")
            result = _retry_manager(
                lambda: _dispatch(database, launch, accepted_input, operation, kwargs),
                replayable=operation in _REPLAYABLE,
            )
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
        return source_digest, accepted_input, _AcceptedLaunch(run_id, launch_id, db.database_identity, db.project_id)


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


def _child_control(database, launch):
    try:
        with database.observe(recover=True, lock_timeout=0) as db:
            run = launch.read(db)
            if run is None or run["state"] != "running":
                return "fenced"
            if run["stop_request_id"] is not None:
                return "stop"
    except Error as error:
        # Keep capturing output while an active transaction or manager
        # restart delays the next control observation.
        if not (_is_busy(error.__cause__) or isinstance(error.__cause__, UnavailableError)):
            raise


def _watch_child(process, database, launch, directory_fd):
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
                control = _child_control(database, launch)
                if control == "fenced":
                    process.kill()
                elif control == "stop":
                    process.send_signal(signal.SIGUSR1)
                    stop_deadline = time.monotonic() + _STOP_GRACE
                check_at = current + _POLL
            _drain_pipes(selector, _POLL)

        # The child has closed its streams. Collect any bytes still buffered
        # in the pipes without waiting on descendants that inherited a stream.
        _drain_after_exit(selector)


class _ChildSpawnError(Exception):
    """The supervisor failed before subprocess.Popen returned a child."""


def _run_child(database, launch, workspace, directory_fd, live, accepted_input):
    tree = workspace / "project"
    process = None
    with ExitStack() as sockets:
        try:
            parent, child = [sockets.enter_context(stream) for stream in socket.socketpair()]

            # Starting the child and a concurrent stop are ordered by this
            # transaction. The shared liveness lock is passed during spawn,
            # before the process can outlive its supervisor.
            def start():
                nonlocal process
                with database.transaction(write=True) as db:
                    run = launch.read(db)
                    if run is None:
                        return False
                    # The Store manager may have committed and then lost
                    # the reply. The same child is still waiting on its RPC.
                    if process is not None and run["state"] == "running":
                        return True
                    if run["state"] != "accepted" or run["stop_request_id"] is not None:
                        return False
                    if process is None:
                        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
                        try:
                            process = subprocess.Popen(
                                process_command(
                                    "automl.experiment.child", child.fileno(), os.getpid(), live.fileno(),
                                ),
                                cwd=tree, env=process_environment(tree), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                pass_fds=(child.fileno(), live.fileno()),
                            )
                        except Exception as error:
                            # Preserve the original spawn error past the
                            # Store transaction's storage error translation.
                            raise _ChildSpawnError() from error
                        finally:
                            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                    db.execute("UPDATE runs SET state='running' WHERE id=?", (launch.run_id,))
                return True

            if not _retry_manager(start, replayable=True):
                return None
            child.close()

            with Connection(os.dup(parent.fileno())) as connection:
                thread = Thread(target=_serve, args=(connection, database, launch, accepted_input))
                thread.start()
                try:
                    _watch_child(process, database, launch, directory_fd)
                finally:
                    parent.shutdown(socket.SHUT_RDWR)
                    thread.join()
            return process.returncode
        except Exception as error:
            if process is None and not isinstance(error, _ChildSpawnError):
                raise _ChildSpawnError() from error
            raise
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()
                process.stdout.close()
                process.stderr.close()


def _execute(database, run_id, launch, workspace, directory_fd, live):
    try:
        accepted = _retry_manager(
            lambda: _accepted_run(database, run_id, launch["request_id"], workspace.name), replayable=True,
        )
    except Exception as error:
        if isinstance(error, Error) and error.code == "not_found":
            return  # The initial acceptance rolled back.
        launch_diagnostics.capture(directory_fd, run_id, workspace.name, "confirm_acceptance", error)
        raise
    if accepted is None:
        return

    returncode = None
    captured_diagnostic = None
    source_digest, accepted_input, accepted_launch = accepted
    if source_digest is not None:
        phase = "read_source"
        try:
            tree = workspace / "project"
            # The accepted run permanently retains its source. Reading that
            # blob needs no transaction while unrelated writers commit.
            archive = database.read_blob(source_digest)
            phase = "extract_source"
            extract_source(archive, tree)
            phase = "install_external_corpora"
            install_external_corpora(tree, launch["external_corpora"])
        except Exception as error:
            captured_diagnostic = launch_diagnostics.capture(directory_fd, run_id, workspace.name, phase, error)
        else:
            try:
                returncode = _run_child(database, accepted_launch, workspace, directory_fd, live, accepted_input)
            except _ChildSpawnError as error:
                captured_diagnostic = launch_diagnostics.capture(
                    directory_fd, run_id, workspace.name, "spawn_child", error.__cause__,
                )
            except Exception:
                traceback.print_exc()
    child_logs = captured_logs(directory_fd) if captured_diagnostic is None else empty_child_logs()
    digests, contents = identify_logs(child_logs)

    def finish():
        diagnostic = launch_diagnostics.prepare(captured_diagnostic)

        def publish(db, prepared, observed_blobs):
            if accepted_launch.same_store(db):
                finalize(
                    database, db, run_id, accepted_launch.launch_id, returncode=returncode,
                    logs={name: prepared[digest] for name, digest in digests.items()},
                    observed_blobs=observed_blobs, diagnostic=diagnostic,
                )
            # The launch directory can be removed when terminal state is
            # visible. Release the capture stream before publishing it.
            try:
                sys.stderr.flush()
                with open(os.devnull, "wb") as sink:
                    os.dup2(sink.fileno(), sys.stderr.fileno())
            except (OSError, ValueError):
                # The work-area stream does not control durable terminal state.
                pass

        _write_blob_records(database, contents, publish)

    # Keep the liveness lock through terminal commit and recovery of a
    # lost reply. A reconciler may otherwise race the finalization retry.
    _retry_manager(finish, replayable=True)


def main(store_dir, run_id, launch_id, ready_fd):
    database = Database(store_dir)
    workspace = launch_workspace(database.root, run_id, launch_id)
    with open_workspace(workspace) as directory_fd:
        def open_local(name, flags):
            return os.open(name, flags | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)

        with open("launch.json", encoding="utf-8", opener=open_local) as source:
            launch = stored_json(source.read(), "writer launch")
        # Keep the descriptor's name outside the launch directory until it
        # closes. The writer.json hard link preserves evidence after exit and
        # the launch directory can be removed on NFS once terminal state is visible.
        with NamedTemporaryFile(prefix=".writer-", dir=workspace.parent) as live:
            fcntl.flock(live, fcntl.LOCK_EX)
            mark = liveness_identity(database.root, run_id, launch_id, directory_fd, live)
            live.write(json_text(
                {**mark, "pid": os.getpid(), "writer_protocol": RUN_CONTROL_VERSION},
            ).encode("ascii"))
            live.flush()
            os.fsync(live.fileno())
            os.link(live.name, "writer.json", dst_dir_fd=directory_fd)
            os.fsync(directory_fd)
            try:
                os.write(ready_fd, _WRITER_READY)
            finally:
                os.close(ready_fd)
            _execute(database, run_id, launch, workspace, directory_fd, live)


if __name__ == "__main__":
    store_dir, run_id, launch_id, ready_fd = sys.argv[1:]
    main(store_dir, int(run_id), launch_id, int(ready_fd))
