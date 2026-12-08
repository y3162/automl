"""Writer rendezvous, liveness and terminal run state."""

from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import errno
import fcntl
import os
import re
from selectors import DefaultSelector, EVENT_READ
import stat
import subprocess
from threading import Thread

from automl.paths import store_path_digest, store_work_directory, sync_path

from . import launch_diagnostics
from .database import BlobPreparationNeeded, PreparedBlob, PreparedBlobChanged, RUN_CONTROL_VERSION
from .facts import record_log
from .values import ACTIVE, TERMINAL, Error, digest_bytes, json_text, parse_json

_STAGES = {
    "train": {"train"},
    "evaluate": {"evaluate"},
    "train_then_evaluate": {"train", "evaluate"},
}
_STAGE_STATES = {*TERMINAL, "pending", "running", "skipped"}
_START_TIMEOUT = 30
_WRITER_READY = b"1"
_LOG_NAMES = ("stdout", "stderr")
_LIVENESS_RECORD_LIMIT = 1024


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run_directory(store, run_id):
    return store_work_directory(store) / "runs" / str(run_id)


def launch_workspace(store, run_id, launch_id):
    if not isinstance(launch_id, str) or not re.fullmatch(r"[a-f0-9]{32}", launch_id):
        raise ValueError("Invalid launch ID")
    return run_directory(store, run_id) / launch_id


@contextmanager
def open_workspace(workspace):
    """Keep accesses to the record and logs relative to one directory."""
    descriptor = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def liveness_identity(store, run_id, launch_id, directory_fd, live):
    """Bind the record to its launch, directory, and actual locked inode."""
    directory_info = os.fstat(directory_fd)
    lock_info = os.fstat(live.fileno())
    return {
        "store_path_digest": store_path_digest(store),
        "run_id": run_id,
        "launch_id": launch_id,
        "directory": [directory_info.st_dev, directory_info.st_ino],
        "lock": [lock_info.st_dev, lock_info.st_ino],
    }


def launch_writer(database, run_id, request_id, external_corpora, launch_id):
    """Publish liveness before the caller commits the accepted run."""
    from .source import process_command, process_environment

    workspace = launch_workspace(database.root, run_id, launch_id)
    process = None
    try:
        workspace.mkdir(parents=True, mode=0o700)
        (workspace / "launch.json").write_text(
            json_text({
                "request_id": request_id,
                "external_corpora": {path: str(target) for path, target in external_corpora.items()},
            }),
            encoding="utf-8",
        )
        ready_read, ready_write = os.pipe()
        try:
            try:
                with (workspace / "writer.stderr").open("wb") as errors:
                    process = subprocess.Popen(
                        process_command("automl.experiment.writer", database.root, run_id,
                                        launch_id, ready_write),
                        cwd=database.root.parent, env=process_environment(workspace=workspace),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=errors, start_new_session=True,
                        pass_fds=(ready_write,),
                    )
            finally:
                os.close(ready_write)
            with DefaultSelector() as readiness:
                readiness.register(ready_read, EVENT_READ)
                if not readiness.select(_START_TIMEOUT) or os.read(ready_read, 1) != _WRITER_READY:
                    raise Error("invalid_config", "The detached writer did not record its liveness.")
        finally:
            os.close(ready_read)

        sync_path(workspace.parent)
    except BaseException as exc:
        if process is not None:
            process.kill()
            process.wait()
        if isinstance(exc, OSError):
            raise Error("invalid_config", f"Cannot start the detached writer: {exc}.") from exc
        raise

    # Reap the detached writer if its caller stays alive. The writer never
    # depends on this thread and continues if the calling process exits.
    Thread(target=process.wait, name=f"automl-writer-{run_id}", daemon=True).start()


def empty_child_logs():
    return dict.fromkeys(_LOG_NAMES, b"")


def captured_logs(directory_fd):
    logs = {}
    for name in _LOG_NAMES:
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        except FileNotFoundError:
            logs[name] = b""
        else:
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise Error("invalid_store", f"Captured {name} must be a regular file.")
                logs[name] = stream.read()
    return logs


def identify_logs(captures):
    """Keep both log names and share storage preparation for identical bytes."""
    digests = {name: digest_bytes(content, "Log content") for name, content in captures.items()}
    contents = {digest: captures[name] for name, digest in digests.items()}
    return digests, contents


def _active_plan(db, run_id, launch_id):
    run = db.execute(
        "SELECT plan, state, stop_request_id FROM runs WHERE id=? AND launch_id=?", (run_id, launch_id),
    ).fetchone()
    if run is None or run["state"] in TERMINAL:
        return None, ()
    if run["state"] not in ACTIVE or run["plan"] not in _STAGES:
        raise Error("invalid_request", f"The state or plan of run {run_id} is unknown.")
    stages = db.execute("SELECT kind, state, reason FROM stages WHERE run_id=?", (run_id,)).fetchall()
    if {stage["kind"] for stage in stages} != _STAGES[run["plan"]] or any(
        stage["state"] not in _STAGE_STATES for stage in stages
    ):
        raise Error("invalid_request", f"Run {run_id} has an unknown stage kind or state.")
    return run, stages


def _close_stages(db, run_id, stages, *, interrupted, first_kind=None, launch_reason=None):
    for stage in stages:
        if stage["state"] == "pending":
            state = "skipped"
            reason = launch_reason if stage["kind"] == first_kind else None
        elif stage["state"] == "running":
            state = "interrupted" if interrupted else "failed"
            reason = None if interrupted else json_text("child exited")
        else:
            continue
        db.execute(
            "UPDATE stages SET state=?, reason=coalesce(reason, ?) WHERE run_id=? AND kind=?",
            (state, reason, run_id, stage["kind"]),
        )


def fence_run(db, run_id, launch_id):
    """Revoke one launch's authority without asserting a process exit."""
    run, stages = _active_plan(db, run_id, launch_id)
    if run is None:
        raise Error("target_changed", "The target launch is no longer active.")
    _close_stages(db, run_id, stages, interrupted=True)
    db.execute("UPDATE runs SET state='interrupted', finished_at=? WHERE id=?", (now(), run_id))


def finalize(database, db, run_id, launch_id, *, returncode, logs, observed_blobs, lost=False, diagnostic=None):
    """Commit the result once the generated child has exited or was never launched."""
    run, stages = _active_plan(db, run_id, launch_id)
    if run is None:
        return
    for name in _LOG_NAMES:
        record_log(database, db, run_id, name, logs[name], reserved=True, observed_blobs=observed_blobs)

    first_kind = "evaluate" if run["plan"] == "evaluate" else "train"
    launch_reason = None
    if diagnostic is not None and run["state"] == "accepted":
        launch_reason = diagnostic.publish_reason(database, db, run_id)
    interrupted = (lost and launch_reason is None) or run["stop_request_id"] is not None
    complete = all(
        stage["state"] == "succeeded"
        or (
            run["plan"] == "train_then_evaluate" and stage["kind"] == "evaluate"
            and stage["state"] == "skipped" and stage["reason"] is not None
        )
        for stage in stages
    )
    _close_stages(db, run_id, stages, interrupted=interrupted, first_kind=first_kind, launch_reason=launch_reason)

    if interrupted:
        state = "interrupted"
    elif returncode == 0 and complete:
        state = "succeeded"
    else:
        state = "failed"
    db.execute("UPDATE runs SET state=?, finished_at=? WHERE id=?", (state, now(), run_id))
    return state


@contextmanager
def _workspace_liveness(store, run_id, launch_id):
    with ExitStack() as stack:
        try:
            workspace = launch_workspace(store, run_id, launch_id)
            directory_fd = stack.enter_context(open_workspace(workspace))
            fd = os.open("writer.json", os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
            live = stack.enter_context(os.fdopen(fd, "r+b"))
            regular = stat.S_ISREG(os.fstat(fd).st_mode)
        except FileNotFoundError:
            yield {"state": "unavailable", "reason": "missing"}, None
            return
        except (OSError, ValueError):
            yield {"state": "unavailable", "reason": "inaccessible"}, None
            return
        if not regular:
            yield {"state": "unavailable", "reason": "invalid"}, None
            return

        try:
            try:
                fcntl.flock(live, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state = "released"
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                state = "locked"
            encoded = live.read(_LIVENESS_RECORD_LIMIT + 1)
            mark = parse_json(encoded.decode("ascii")) if len(encoded) <= _LIVENESS_RECORD_LIMIT else None
            identity = liveness_identity(store, run_id, launch_id, directory_fd, live)
        except (Error, OSError, ValueError):
            yield {"state": "unavailable", "reason": "invalid"}, None
            return
        pid = mark.get("pid") if isinstance(mark, dict) else None
        expected = {**identity, "pid": pid}
        current = {**expected, "writer_protocol": RUN_CONTROL_VERSION}
        if type(pid) is not int or pid <= 0 or json_text(mark) not in (json_text(expected), json_text(current)):
            yield {"state": "unavailable", "reason": "invalid"}, None
            return
        yield {"state": state, "record": mark}, directory_fd if state == "released" else None


def writer_observation(store, run_id, launch_id):
    """Observe a matching record without adopting an execution outcome."""
    with _workspace_liveness(store, run_id, launch_id) as (observation, _):
        return observation


@contextmanager
def _released_workspace(store, run_id, launch_id):
    # Keep the matching lock while reading logs from the same directory.
    with _workspace_liveness(store, run_id, launch_id) as (_, directory_fd):
        yield directory_fd


def writer_exited(store, run_id, launch_id):
    """Probe for a released liveness lock without changing the store."""
    with _released_workspace(store, run_id, launch_id) as directory_fd:
        return directory_fd is not None


class _PrepareReconciliation(Exception):
    """Leave the current SQLite transaction to prepare evidence of an exit."""


def _reconcile_run(database, db, run_id, captures, prepared, observed_blobs):
    """Check the current run before using any prepared exit evidence."""
    row = db.execute("SELECT state, launch_id FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None or row["state"] not in ACTIVE:
        return row["state"] if row is not None else None
    launch_id = row["launch_id"]
    key = (run_id, launch_id)
    if key not in captures and writer_exited(database.root, run_id, launch_id):
        raise _PrepareReconciliation(run_id, launch_id, row["state"])
    capture = captures.get(key)
    if capture is None:
        return row["state"]
    digests, diagnostic = capture
    logs = {name: prepared[digest] for name, digest in digests.items()}
    return finalize(
        database, db, run_id, launch_id, returncode=None, logs=logs,
        observed_blobs=observed_blobs, lost=True, diagnostic=diagnostic,
    )


def retry_reconciliation(database, stack, operation, *, expired=lambda: False):
    """Retry an operation after capturing and staging evidence outside its transaction."""
    captures = {}
    contents = {}
    prepared = {}
    extra_digests = set()
    while not expired():
        observed_blobs = {digest: database.observe_blob(digest) for digest in sorted(extra_digests.union(contents))}
        if expired():
            break

        def reconcile(db, run_id):
            return _reconcile_run(database, db, run_id, captures, prepared, observed_blobs)

        try:
            return operation(reconcile, observed_blobs)
        except _PrepareReconciliation as request:
            if expired():
                break
            run_id, launch_id, state = request.args
            # Reacquire the evidence after rolling back the operation. Keep
            # the matching lock until the operation completes or is rejected.
            directory_fd = stack.enter_context(_released_workspace(database.root, run_id, launch_id))
            capture = None
            if directory_fd is not None:
                diagnosis = None
                if state == "accepted":
                    diagnosis = launch_diagnostics.recovered_capture(directory_fd, run_id, launch_id)
                child_logs = captured_logs(directory_fd) if diagnosis is None else empty_child_logs()
                digests, captured = identify_logs(child_logs)
                contents.update(captured)
                for digest in captured:
                    prepared.setdefault(digest, PreparedBlob(None, digest))
                capture = digests, launch_diagnostics.prepare(diagnosis)
            captures[run_id, launch_id] = capture
        except BlobPreparationNeeded as request:
            if expired():
                break
            for digest in request.digests:
                prepared[digest] = stack.enter_context(database.prepare_blob(contents[digest], digest=digest))
        except PreparedBlobChanged as error:
            extra_digests.update(error.digests)
        except launch_diagnostics.PrepareTraceback as request:
            if expired():
                break
            request.prepare(database, stack)
        except launch_diagnostics.TracebackTransactionAborted:
            continue
    return None
