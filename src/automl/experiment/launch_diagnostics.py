"""Capture and retain exceptions raised by the writer before it starts a child."""

import os
import stat
import sys
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime

from .database import BlobPreparationNeeded, PreparedBlob, PreparedBlobChanged
from .facts import record_log
from .manager import DatabaseError, UnavailableError
from .values import Error, digest_bytes, json_text, stored_json


_MARK = "launch-failure.json"
_TRACEBACK_LOG = "writer.launch_traceback"
_PHASES = {"confirm_acceptance", "read_source", "extract_source", "install_external_corpora", "spawn_child"}


class PrepareTraceback(Exception):
    """Stage or observe the traceback after releasing the Store write transaction."""

    def __init__(self, diagnostic, *, stage_blob):
        self.diagnostic = diagnostic
        self.stage_blob = stage_blob

    def prepare(self, database, staging):
        if self.stage_blob:
            self.diagnostic.stage(database, staging)
        else:
            self.diagnostic.observe(database)


class TracebackTransactionAborted(Exception):
    """Restart the aborted transaction with the failure reason and without its traceback."""


def _utf8(text):
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _message(error):
    try:
        return _utf8(str(error))
    except BaseException:
        return "<exception message unavailable>"


def capture(directory_fd, run_id, launch_id, phase, error):
    """Remember the observed cause and then capture its traceback."""
    kind = type(error)
    diagnostic = {
        "run_id": run_id,
        "launch_id": launch_id,
        "origin": "writer",
        "phase": phase,
        "observed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "exception_type": _utf8(f"{kind.__module__}.{kind.__qualname__}"),
        "exception_message": _message(error),
        "capture_error": None,
        "traceback": None,
    }
    try:
        formatted = "".join(traceback.format_exception(error))
        diagnostic["traceback"] = _utf8(formatted)
    except BaseException as capture_error:
        diagnostic["capture_error"] = _message(capture_error)

    # A recovering observer can use this evidence if the writer dies before
    # terminal commit. An error here does not invalidate the in-memory capture.
    try:
        temporary = _MARK + ".tmp"
        descriptor = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd,
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(json_text(diagnostic).encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, _MARK, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
            os.fsync(directory_fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
    except OSError:
        pass

    try:
        if diagnostic["traceback"] is not None:
            print(diagnostic["traceback"], file=sys.stderr, end="", flush=True)
        else:
            print(f"{diagnostic['exception_type']}: {diagnostic['exception_message']}", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass
    return diagnostic


def recovered_capture(directory_fd, run_id, launch_id):
    """Read a completed diagnostic from the verified launch workspace."""
    try:
        descriptor = os.open(_MARK, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return None
            evidence = stored_json(stream.read().decode("utf-8"), "writer launch diagnostic")
    except (Error, OSError, UnicodeError):
        return None
    if not isinstance(evidence, dict):
        return None
    if type(evidence.get("run_id")) is not int or (evidence["run_id"], evidence.get("launch_id")) != (run_id, launch_id):
        return None
    phase = evidence.get("phase")
    if evidence.get("origin") != "writer" or not isinstance(phase, str) or phase not in _PHASES:
        return None
    if any(not isinstance(evidence.get(field), str) for field in ("exception_type", "exception_message", "observed_at")):
        return None
    trace = evidence.get("traceback")
    error = evidence.get("capture_error")
    if not ((isinstance(trace, str) and error is None) or (trace is None and isinstance(error, str))):
        return None
    return evidence


@dataclass
class PreparedDiagnostic:
    fields: dict
    traceback_bytes: bytes | None = None
    traceback_blob: PreparedBlob | None = None
    traceback_observation: tuple | None = None

    def _storage_failed(self, error):
        self.traceback_bytes = None
        self.traceback_blob = None
        self.fields.update(traceback_status="storage_failed", traceback_error=_message(error))

    def stage(self, database, staging):
        try:
            self.traceback_blob = staging.enter_context(
                database.prepare_blob(self.traceback_bytes, digest=self.traceback_blob.digest),
            )
        except (Error, OSError) as error:
            self._storage_failed(error)

    def observe(self, database):
        try:
            self.traceback_observation = database.observe_blob(self.traceback_blob.digest)
        except (Error, OSError) as error:
            self._storage_failed(error)

    def publish_reason(self, database, db, run_id):
        """Attach the optional traceback and encode the reason for the first skipped stage."""
        payload = {**self.fields, "traceback_digest": None, "traceback_log_id": None}
        if self.traceback_blob is not None:
            digest = self.traceback_blob.digest
            observed = {digest: self.traceback_observation} if self.traceback_observation is not None else {}
            try:
                log_id = record_log(
                    database, db, run_id, _TRACEBACK_LOG, self.traceback_blob, reserved=True,
                    observed_blobs=observed,
                )
            except BlobPreparationNeeded as error:
                raise PrepareTraceback(self, stage_blob=True) from error
            except PreparedBlobChanged as error:
                raise PrepareTraceback(self, stage_blob=False) from error
            except UnavailableError:
                raise
            except DatabaseError as error:
                # A failed DuckDB statement can abort the transaction. Retry
                # the diagnostic in a new transaction without its traceback.
                self._storage_failed(error)
                raise TracebackTransactionAborted() from error
            except (Error, OSError) as error:
                payload.update(traceback_status="storage_failed", traceback_error=_message(error))
            else:
                payload.update(traceback_status="saved", traceback_digest=digest, traceback_log_id=log_id)
        return json_text({"launch_diagnostic": payload})


def prepare(captured):
    """Identify captured bytes outside the Store write transaction."""
    if captured is None:
        return None
    trace = captured["traceback"]
    fields = {key: value for key, value in captured.items() if key not in {"traceback", "capture_error"}}
    prepared = PreparedDiagnostic(fields)
    if trace is None:
        fields.update(traceback_status="capture_failed", traceback_error=captured["capture_error"])
        return prepared
    prepared.traceback_bytes = trace.encode("utf-8")
    prepared.traceback_blob = PreparedBlob(None, digest_bytes(prepared.traceback_bytes))
    return prepared
