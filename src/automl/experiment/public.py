"""Public operations on one local experiment store."""

import time
from contextlib import ExitStack
from time import monotonic as transport_clock

from . import acceptance, administration, lifecycle, operations, records
from .database import Database, PublicationError, _is_busy
from .manager import UnavailableError
from .values import ACTIVE, TERMINAL, Error, Result, json_text, nonempty, stored_json


_NORMALIZE = {
    "judge": operations.normalize_judge,
    "read": records.normalize_read,
    "status": operations.normalize_run,
    "stop": operations.normalize_run,
    "wait": operations.normalize_wait,
    "delete_checkpoint_state": operations.normalize_delete,
    **administration.NORMALIZE,
}


def _receipt(conn, request_id):
    if request_id is None:
        return None
    return conn.execute(
        "SELECT operation, arguments, result FROM requests WHERE request_id = ?", (request_id,),
    ).fetchone()


def _replay(receipt, operation, encoded):
    if receipt is None:
        return None
    if receipt["operation"] != operation:
        raise Error("request_conflict", "The request ID already identifies another operation.")
    if receipt["arguments"] != encoded:
        raise Error("request_conflict", "The arguments differ from the accepted request.")
    previous = stored_json(receipt["result"], "request result")
    if not isinstance(previous, dict):
        raise Error("invalid_store", "The stored request result must be a JSON object.")
    return previous


def _prepare(conn, operation, request_id, fields):
    """Match a request's identity before testing current admission conditions."""
    receipt = _receipt(conn, request_id)
    if receipt is not None and receipt["operation"] != operation:
        raise Error("request_conflict", "The request ID already identifies another operation.")
    try:
        arguments = _NORMALIZE[operation](**fields)
        encoded = json_text(arguments)
    except Error as error:
        if receipt is not None:
            raise Error("request_conflict", "The arguments differ from the accepted request.") from error
        raise

    return arguments, encoded, _replay(receipt, operation, encoded)


def _insert_request(conn, request_id, operation, encoded):
    # Mutations may refer back to this receipt through immediate foreign keys.
    conn.execute(
        "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, ?, ?, '{}')",
        (request_id, operation, encoded),
    )


def _save_response(conn, request_id, payload):
    conn.execute("UPDATE requests SET result = ? WHERE request_id = ?", (json_text(payload), request_id))


def _is_terminal(state):
    if state in TERMINAL:
        return True
    if state in ACTIVE:
        return False
    raise Error("invalid_request", f"Cannot wait for an unrecognized run state {state!r}.")


class Store:
    """Operate on store.duckdb and blobs/ through the Store's local manager."""

    def __init__(self, store_dir, *, read_only=False):
        self._database = Database(store_dir, read_only=read_only)
        self.read_only = read_only

    def _request(self, operation, request_id):
        if self.read_only and operation not in {"status", "wait", "read"}:
            raise Error("invalid_request", "This operation requires a writable store.")
        if request_id is not None or (not self.read_only and operation != "read"):
            nonempty(request_id, "request_id")
        return None if self.read_only else request_id

    def _lookup_response(self, operation, request_id, encoded, *, settle_write=False):
        try:
            # A lost COMMIT reply can leave the live owner finishing that commit.
            # Acquire its writer slot before deciding that the receipt is absent.
            with self._database.observe(recover=True, settle_write=settle_write) as conn:
                previous = _replay(_receipt(conn, request_id), operation, encoded)
                if previous is not None and operation in administration.NORMALIZE:
                    arguments = stored_json(encoded, "run control arguments")
                    administration.require_identity(conn, arguments["target"])
                return previous
        except Error as error:
            if error.code != "not_found":
                raise
            return None

    def _sync_response(self, operation, request_id, previous):
        try:
            self._database.sync_publication()
        except OSError as error:
            raise Error(
                "durability_error", f"The accepted request could not be synchronized ({error}).",
                acceptance="accepted", operation=operation, request_id=request_id, result=previous,
            ) from error

    def _resolve_write_failure(self, operation, request_id, encoded, error, *, allow_replay=False):
        metadata = {"operation": operation, "request_id": request_id}
        try:
            previous = self._lookup_response(operation, request_id, encoded,
                                             settle_write=isinstance(error, PublicationError))
        except Error as observation_error:
            if observation_error.code == "request_conflict":
                raise Error(
                    observation_error.code, observation_error.detail, acceptance="rejected", **metadata,
                ) from error
            raise Error(
                "acceptance_unknown", f"{error.detail} The receipt could not be checked ({observation_error.detail})",
                acceptance="unknown", **metadata,
            ) from error
        if previous is None:
            raise Error(error.code, error.detail, acceptance="rejected", **metadata) from error
        if allow_replay:
            # Another caller accepted the same request during our preparation.
            self._sync_response(operation, request_id, previous)
            return Result(previous)
        raise Error(
            "durability_error", error.detail, acceptance="accepted", result=previous, **metadata,
        ) from error

    def _reconcile_and_call(self, operation, request_id, action, **options):
        result = None
        try:
            with ExitStack() as stack:
                result = lifecycle.retry_reconciliation(self._database, stack, action, **options)
        except OSError as error:
            if isinstance(result, Result):
                raise Error(
                    "preparation_cleanup_error", f"Cannot release the prepared run logs ({error}).",
                    acceptance="accepted", operation=operation, request_id=request_id, result=result.payload,
                ) from error
            raise Error("invalid_store", f"Cannot prepare the captured run logs ({error}).") from error
        return result

    def _execute(self, operation, request_id, fields):
        request_id = self._request(operation, request_id)

        def execute(reconcile, observed_blobs):
            return self._execute_request(operation, request_id, fields, reconcile, observed_blobs)

        return self._reconcile_and_call(operation, request_id, execute)

    def _execute_request(self, operation, request_id, fields, reconcile, observed_blobs):
        database = self._database
        write = not self.read_only
        try:
            with database.transaction(write=write, create=operation == "judge") as conn:
                arguments, encoded, previous = _prepare(conn, operation, request_id, fields)
                if previous is None:
                    if request_id is not None:
                        _insert_request(conn, request_id, operation, encoded)

                    if operation == "status":
                        if not self.read_only:
                            reconcile(conn, arguments["run_id"])
                        payload = operations.status_payload(conn, arguments["run_id"])
                    elif operation == "judge":
                        payload = operations.judge(conn, request_id, arguments)
                    elif operation == "stop":
                        payload = operations.stop(conn, request_id, arguments)
                    elif operation == "delete_checkpoint_state":
                        payload = operations.delete_checkpoint_state(
                            database, conn, arguments, reconcile=reconcile, observed_blobs=observed_blobs,
                        )
                    elif operation in administration.NORMALIZE:
                        payload = administration.apply(
                            database, conn, request_id, operation, arguments,
                            reconcile=reconcile, observed_blobs=observed_blobs,
                        )
                    else:
                        raise AssertionError(operation)

                    if request_id is not None:
                        _save_response(conn, request_id, payload)
                    return Result(payload)
                if operation in administration.NORMALIZE:
                    administration.require_identity(conn, arguments["target"])
        except PublicationError as error:
            return self._resolve_write_failure(operation, request_id, encoded, error)
        self._sync_response(operation, request_id, previous)
        return Result(previous)

    def _accept_start(self, request_id, arguments, encoded, prepared):
        database = self._database

        def execute(reconcile, observed_blobs):
            observed_blobs.update(acceptance.observe_start_inputs(database, arguments, prepared))
            with database.transaction(write=True, create=True) as conn:
                previous = _replay(_receipt(conn, request_id), "start", encoded)
                if previous is None:
                    _insert_request(conn, request_id, "start", encoded)
                    run_id, launch_id = acceptance.accept_start(
                        database, conn, request_id=request_id, arguments=arguments,
                        prepared=prepared, observed_blobs=observed_blobs, reconcile=reconcile,
                    )
                    payload = {"run_id": run_id}
                    _save_response(conn, request_id, payload)
                    lifecycle.launch_writer(database, run_id, request_id, prepared.external_links, launch_id)
                    return Result(payload)
            self._sync_response("start", request_id, previous)
            return Result(previous)

        return self._reconcile_and_call("start", request_id, execute)

    def start(self, *, request_id=None, project_root=None, **fields):
        """Accept a plan and its named components, then return its run_id."""
        request_id = self._request("start", request_id)
        encoded = None
        result = None
        try:
            arguments, content = acceptance.normalize_start(**fields)
            encoded = json_text(arguments)
            previous = self._lookup_response("start", request_id, encoded)
            if previous is not None:
                self._sync_response("start", request_id, previous)
                return Result(previous)
            # Freeze mutable Python settings at the same identity used for the receipt.
            arguments = stored_json(encoded, "start arguments")
            with acceptance.prepare_start(self._database, arguments, content, project_root) as prepared:
                result = self._accept_start(request_id, arguments, encoded, prepared)
            return result
        except OSError as error:
            if result is not None:
                raise Error(
                    "preparation_cleanup_error", f"Cannot remove staged start files ({error}).",
                    acceptance="accepted", operation="start", request_id=request_id, result=result.payload,
                ) from error
            failure = Error("invalid_store", f"Cannot prepare the start ({error}).")
            return self._resolve_write_failure("start", request_id, encoded, failure, allow_replay=True)
        except Error as error:
            if error.acceptance is not None:
                raise
            return self._resolve_write_failure(
                "start", request_id, encoded, error, allow_replay=not isinstance(error, PublicationError),
            )

    def status(self, *, request_id=None, **fields):
        """Return the current state and stages of run_id."""
        return self._execute("status", request_id, fields)

    def wait(self, *, request_id=None, **fields):
        """Return the latest committed state observed within the wait budget."""
        request_id = self._request("wait", request_id)
        started = time.monotonic()
        database = self._database
        try:
            arguments = operations.normalize_wait(**fields)
            encoded = json_text(arguments)
        except Error:
            if request_id is not None:
                # An existing receipt still takes precedence over an invalid retry.
                with database.observe(recover=True) as conn:
                    _prepare(conn, "wait", request_id, fields)
            raise
        run_id, timeout = arguments["run_id"], arguments["timeout"]

        def expired():
            return timeout is not None and time.monotonic() - started >= timeout

        def observation_deadline():
            if timeout is None or timeout == 0:
                return None
            elapsed = time.monotonic() - started
            # Avoid converting arbitrarily large integer timeouts to floats.
            budget = .25 if timeout >= elapsed + .25 else max(0, timeout - elapsed)
            return transport_clock() + budget

        def reconcile_before_deadline(reconcile, _):
            with database.transaction(write=True, lock_timeout=0, rpc_deadline=observation_deadline()) as conn:
                return not expired() and reconcile(conn, run_id) in TERMINAL

        payload = {
            "run_id": run_id, "state": None, "finished_at": None, "stop_request_id": None,
            "stages": None, "observed_at": None, "deadline_reached": True,
        }
        previous = None
        retry_observation = True
        # Zero allows one observation attempt without waiting for a transaction lock.
        while timeout == 0 or not expired():
            launch_id = None
            try:
                with database.observe(
                    recover=not self.read_only, lock_timeout=0, rpc_deadline=observation_deadline(),
                ) as conn:
                    previous = _replay(_receipt(conn, request_id), "wait", encoded)
                    if previous is not None:
                        break
                    snapshot = operations.status_payload(conn, run_id)
                    observed_at = lifecycle.now()
                    if timeout != 0 and expired():
                        break
                    terminal = _is_terminal(snapshot["state"])
                    if not self.read_only and not terminal and timeout != 0:
                        launch_id = conn.execute("SELECT launch_id FROM runs WHERE id=?", (run_id,)).fetchone()[0]
            except Error as error:
                if retry_observation and isinstance(error.__cause__, UnavailableError):
                    # A replacement manager can open a fresh snapshot. Preserve
                    # the last observation and the caller's original deadline.
                    retry_observation = False
                elif not _is_busy(error.__cause__):
                    raise
            else:
                retry_observation = True
                payload = {**snapshot, "observed_at": observed_at, "deadline_reached": not terminal}
                if terminal:
                    break
            if timeout == 0 or expired():
                break
            if launch_id is not None and lifecycle.writer_exited(database.root, run_id, launch_id):
                # Reconciliation has its own commit. Only an ensuing snapshot
                # can observe the resulting state, and only within the budget.
                try:
                    reconciled = self._reconcile_and_call(
                        "wait", request_id, reconcile_before_deadline, expired=expired,
                    )
                except Error as error:
                    if not _is_busy(error.__cause__):
                        raise
                else:
                    if reconciled:
                        continue
            elapsed = time.monotonic() - started
            # Compare before subtracting to support arbitrary JSON integer timeouts.
            delay = .05 if timeout is None or timeout >= elapsed + .05 else timeout - elapsed
            if delay <= 0:
                break
            time.sleep(delay)

        if request_id is None:
            return Result(payload)
        if previous is not None:
            self._sync_response("wait", request_id, previous)
            return Result(previous)
        return self._record_wait(request_id, encoded, payload)

    def _record_wait(self, request_id, encoded, payload):
        # Storage may have to wait for concurrent writers. Save the chosen
        # observation without reading the run state again.
        try:
            with self._database.transaction(write=True) as conn:
                previous = _replay(_receipt(conn, request_id), "wait", encoded)
                if previous is None:
                    _insert_request(conn, request_id, "wait", encoded)
                    _save_response(conn, request_id, payload)
        except PublicationError as error:
            return self._resolve_write_failure("wait", request_id, encoded, error)
        if previous is not None:
            self._sync_response("wait", request_id, previous)
            return Result(previous)
        return Result(payload)

    def stop(self, *, request_id=None, **fields):
        """Request interruption of run_id. The writer confirms when the child has exited."""
        return self._execute("stop", request_id, fields)

    def read(self, *, request_id=None, **fields):
        """Read a record or a history page. Supply a request ID to record the result."""
        request_id = self._request("read", request_id)
        return self._database.retry_blob_read(
            lambda observed_reads: self._read_request(request_id, fields, observed_reads),
        )

    def _read_request(self, request_id, fields, observed_reads):
        database = self._database
        previous = None
        try:
            with database.transaction(write=request_id is not None) as conn:
                arguments, encoded, previous = _prepare(conn, "read", request_id, fields)
                payload = records.read_payload(conn, arguments) if previous is None else previous
                blobs = records.result_blobs(database, conn, arguments, payload, observed_reads=observed_reads)
                if previous is None and request_id is not None:
                    _insert_request(conn, request_id, "read", encoded)
                    _save_response(conn, request_id, payload)
        except PublicationError as error:
            return self._resolve_write_failure("read", request_id, encoded, error)
        except Error as error:
            if previous is None:
                raise
            self._sync_response("read", request_id, previous)
            raise Error(error.code, error.detail, acceptance="accepted", operation="read",
                        request_id=request_id, result=previous) from error
        if previous is not None:
            self._sync_response("read", request_id, previous)
        return Result(payload, blobs)

    def judge(self, *, request_id=None, **fields):
        """Append a judgment with its body, optional corrects_id and evidence."""
        return self._execute("judge", request_id, fields)

    def recover_run(self, *, request_id=None, **fields):
        """Fence a launch and choose which automatic protections to retain."""
        return self._execute("recover_run", request_id, fields)

    def protect_checkpoints(self, *, request_id=None, **fields):
        """Record run-owned protections for specified retained checkpoints."""
        return self._execute("protect_checkpoints", request_id, fields)

    def release_protection(self, *, request_id=None, **fields):
        """Release specified administrative protections or continuation occupancy."""
        return self._execute("release_protection", request_id, fields)

    def delete_checkpoint_state(self, *, request_id=None, **fields):
        """Release unprotected state and process pending blob collection."""
        operation = "delete_checkpoint_state"
        result = self._execute(operation, request_id, fields)
        try:
            self._database.collect_pending_blobs()
        except Error as error:
            raise Error(
                "blob_collection_failed", error.detail, acceptance="accepted",
                operation=operation, request_id=request_id, result=result.payload,
            ) from error
        return result
