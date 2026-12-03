"""Writer rendezvous, liveness and terminal run state."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
from selectors import DefaultSelector, EVENT_READ
import stat
import subprocess
from tempfile import mkdtemp
from threading import Thread

from automl.paths import store_work_directory, sync_path

from .facts import record_log
from .values import ACTIVE, TERMINAL, Error, json_text, parse_json

_STAGES = {
    "train": {"train"},
    "evaluate": {"evaluate"},
    "train_then_evaluate": {"train", "evaluate"},
}
_STAGE_STATES = {*TERMINAL, "pending", "running", "skipped"}
_START_TIMEOUT = 30
_WRITER_READY = b"1"
_LOG_NAMES = ("stdout", "stderr")


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run_directory(store, run_id):
    return store_work_directory(store) / "runs" / str(run_id)


def active_workspace(store, run_id):
    directory = run_directory(store, run_id)
    try:
        name = (directory / "current").read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return None
    if re.fullmatch(r"writer-[a-z0-9_]+", name):
        return directory / name
    return None


def launch_writer(database, run_id, request_id, external_corpora):
    """Publish liveness before the caller commits the accepted run."""
    from .source import process_command, process_environment

    directory = run_directory(database.root, run_id)
    process = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        workspace = Path(mkdtemp(prefix="writer-", dir=directory))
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
                                        workspace, ready_write),
                        cwd=database.root.parent, env=process_environment(), stdin=subprocess.DEVNULL,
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

        # A rolled-back allocation may reuse the same run ID. Each attempt
        # owns a different lock, and only the selected writer may claim the run.
        publication = workspace / "publish"
        publication.write_text(workspace.name, encoding="ascii")
        sync_path(publication)
        publication.replace(directory / "current")
        sync_path(directory)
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


def captured_logs(workspace):
    logs = {}
    for name in _LOG_NAMES:
        try:
            logs[name] = (workspace / name).read_bytes()
        except FileNotFoundError:
            logs[name] = b""
    return logs


def finalize(database, db, run_id, *, returncode, logs, lost=False):
    """Commit the result once the generated child has exited or was never launched."""
    run = db.execute("SELECT plan, state, stop_request_id FROM runs WHERE id=?", (run_id,)).fetchone()
    if run is None or run["state"] in TERMINAL:
        return
    if run["state"] not in ACTIVE or run["plan"] not in _STAGES:
        raise Error("invalid_request", f"The state or plan of run {run_id} is unknown.")
    stages = db.execute("SELECT kind, state, reason FROM stages WHERE run_id=?", (run_id,)).fetchall()
    if {stage["kind"] for stage in stages} != _STAGES[run["plan"]] or any(
        stage["state"] not in _STAGE_STATES for stage in stages
    ):
        raise Error("invalid_request", f"Run {run_id} has an unknown stage kind or state.")

    interrupted = lost or run["stop_request_id"] is not None
    complete = all(
        stage["state"] == "succeeded"
        or (
            run["plan"] == "train_then_evaluate" and stage["kind"] == "evaluate"
            and stage["state"] == "skipped" and stage["reason"] is not None
        )
        for stage in stages
    )
    for stage in stages:
        if stage["state"] == "pending":
            state, reason = "skipped", None
        elif stage["state"] == "running":
            state = "interrupted" if interrupted else "failed"
            reason = None if interrupted else json_text("child exited")
        else:
            continue
        db.execute(
            "UPDATE stages SET state=?, reason=coalesce(reason, ?) WHERE run_id=? AND kind=?",
            (state, reason, run_id, stage["kind"]),
        )

    for name in _LOG_NAMES:
        record_log(database, db, run_id, name, logs.get(name, b""), reserved=True)
    if interrupted:
        state = "interrupted"
    elif returncode == 0 and complete:
        state = "succeeded"
    else:
        state = "failed"
    db.execute("UPDATE runs SET state=?, finished_at=? WHERE id=?", (state, now(), run_id))


@contextmanager
def _released_workspace(store, run_id):
    workspace = active_workspace(store, run_id)
    if workspace is None:
        yield None
        return
    try:
        fd = os.open(workspace / "writer.json", os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        yield None
        return
    with os.fdopen(fd, "r+b") as live:
        if not stat.S_ISREG(os.fstat(live.fileno()).st_mode):
            yield None
            return
        try:
            fcntl.flock(live, fcntl.LOCK_EX | fcntl.LOCK_NB)
            mark = parse_json(live.read(256).decode("ascii"))
        except (Error, OSError, ValueError):
            mark = None
        pid = mark.get("pid") if isinstance(mark, dict) else None
        yield workspace if type(pid) is int and pid > 0 else None


def writer_exited(store, run_id):
    """Probe for a released liveness lock without changing the store."""
    with _released_workspace(store, run_id) as workspace:
        return workspace is not None


def reconcile_run(database, db, run_id):
    """Leave a run active until an exclusive lock confirms both processes ended."""
    row = db.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None or row["state"] not in ACTIVE:
        return row["state"] if row is not None else None
    with _released_workspace(database.root, run_id) as workspace:
        if workspace is None:
            return row["state"]
        finalize(database, db, run_id, returncode=None, logs=captured_logs(workspace), lost=True)
    return "interrupted"
