"""Public operations on one local experiment store."""

import time

from . import acceptance, lifecycle, operations, records
from .database import Database
from .values import ACTIVE, TERMINAL, Error, Result, json_text, nonempty, stored_json


_NORMALIZE = {
    "start": acceptance.normalize_start,
    "judge": operations.normalize_judge,
    "read": records.normalize_read,
    "status": operations.normalize_run,
    "stop": operations.normalize_run,
    "wait": operations.normalize_wait,
    "delete_checkpoint_state": operations.normalize_delete,
}


def _prepare(conn, operation, request_id, fields):
    """Match a request's identity before testing current admission conditions."""
    receipt = None
    if request_id is not None:
        receipt = conn.execute(
            "SELECT operation, arguments, result FROM requests WHERE request_id = ?", (request_id,),
        ).fetchone()
    if receipt is not None and receipt["operation"] != operation:
        raise Error("request_conflict", "The request ID already identifies another operation.")

    content = None
    try:
        normalized = _NORMALIZE[operation](**fields)
        if operation == "start":
            arguments, content = normalized
        else:
            arguments = normalized
        encoded = json_text(arguments)
    except Error as error:
        if receipt is not None:
            raise Error("request_conflict", "The arguments differ from the accepted request.") from error
        raise

    previous = None
    if receipt is not None:
        if receipt["arguments"] != encoded:
            raise Error("request_conflict", "The arguments differ from the accepted request.")
        previous = stored_json(receipt["result"], "request result")
        if not isinstance(previous, dict):
            raise Error("invalid_store", "The stored request result must be a JSON object.")
    return arguments, encoded, content, previous


def _is_terminal(state):
    if state in TERMINAL:
        return True
    if state in ACTIVE:
        return False
    raise Error("invalid_request", f"Cannot wait for an unrecognized run state {state!r}.")


class Store:
    """Operate on the store.sqlite and blobs/ in store_dir."""

    def __init__(self, store_dir, *, read_only=False):
        self._database = Database(store_dir, read_only=read_only)
        self.read_only = read_only

    def _request(self, operation, request_id):
        if self.read_only and operation not in {"status", "wait", "read"}:
            raise Error("invalid_request", "This operation requires a writable store.")
        if not self.read_only or request_id is not None:
            nonempty(request_id, "request_id")
        return None if self.read_only else request_id

    def _result(self, conn, operation, arguments, payload):
        blobs = {}
        if operation == "read":
            blobs = records.result_blobs(self._database, conn, arguments, payload)
        return Result(payload, blobs)

    def _execute(self, operation, request_id, fields, *, project_root=None):
        request_id = self._request(operation, request_id)
        database = self._database
        collect = None
        with database.transaction(write=not self.read_only, create=operation in {"start", "judge"}) as conn:
            arguments, encoded, content, previous = _prepare(conn, operation, request_id, fields)
            if previous is not None:
                return self._result(conn, operation, arguments, previous)
            if request_id is not None:
                # Mutations may refer back to this receipt through immediate foreign keys.
                conn.execute(
                    "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, ?, ?, '{}')",
                    (request_id, operation, encoded),
                )

            if operation == "start":
                run_id, links = acceptance.accept_start(
                    database, conn, arguments=arguments, prediction_content=content, project_root=project_root,
                )
                payload = {"run_id": run_id}
                lifecycle.launch_writer(database, run_id, request_id, links)
            elif operation == "status":
                if not self.read_only:
                    lifecycle.reconcile_run(database, conn, arguments["run_id"])
                payload = operations.status_payload(conn, arguments["run_id"])
            elif operation == "read":
                payload = records.read_payload(conn, arguments)
            elif operation == "judge":
                payload = operations.judge(conn, request_id, arguments)
            elif operation == "stop":
                payload = operations.stop(conn, request_id, arguments)
            elif operation == "delete_checkpoint_state":
                payload, collect = operations.delete_checkpoint_state(database, conn, arguments)
            else:
                raise AssertionError(operation)

            if request_id is not None:
                conn.execute("UPDATE requests SET result = ? WHERE request_id = ?", (json_text(payload), request_id))
            result = self._result(conn, operation, arguments, payload)
        if collect is not None:
            database.collect_blob(collect)
        return result

    def start(self, *, request_id=None, project_root=None, **fields):
        """Accept a plan and its named components, then return its run_id."""
        return self._execute("start", request_id, fields, project_root=project_root)

    def status(self, *, request_id=None, **fields):
        """Return the current state and stages of run_id."""
        return self._execute("status", request_id, fields)

    def wait(self, *, request_id=None, **fields):
        """Wait for run_id to finish or return a snapshot after timeout seconds."""
        request_id = self._request("wait", request_id)
        started = time.monotonic()
        while True:
            # A component probe can hold the write lock for several seconds.
            # Observe committed state on time even when its receipt has to wait.
            with self._database.observe(recover=not self.read_only) as conn:
                arguments, encoded, _, previous = _prepare(conn, "wait", request_id, fields)
                if previous is not None:
                    return Result(previous)
                run_id, timeout = arguments["run_id"], arguments["timeout"]
                payload = operations.status_payload(conn, run_id)
                terminal = _is_terminal(payload["state"])
                lost = not self.read_only and not terminal and lifecycle.writer_exited(self._database.root, run_id)
            elapsed = time.monotonic() - started
            if lost or terminal or (timeout is not None and elapsed >= timeout):
                if self.read_only:
                    return Result(payload)
                with self._database.transaction(write=True) as conn:
                    _, _, _, previous = _prepare(conn, "wait", request_id, fields)
                    if previous is not None:
                        return Result(previous)
                    if lost:
                        lifecycle.reconcile_run(self._database, conn, run_id)
                        payload = operations.status_payload(conn, run_id)
                        terminal = _is_terminal(payload["state"])
                        if not terminal and (timeout is None or time.monotonic() - started < timeout):
                            # Liveness evidence changed before the write lock was acquired.
                            continue
                    conn.execute(
                        "INSERT INTO requests (request_id, operation, arguments, result) VALUES (?, 'wait', ?, ?)",
                        (request_id, encoded, json_text(payload)),
                    )
                return Result(payload)
            # Compare before subtracting to support arbitrary JSON integer timeouts.
            delay = .05 if timeout is None or timeout >= elapsed + .05 else timeout - elapsed
            time.sleep(max(0, delay))

    def stop(self, *, request_id=None, **fields):
        """Request interruption of run_id. The writer confirms when the child has exited."""
        return self._execute("stop", request_id, fields)

    def read(self, *, request_id=None, **fields):
        """Return the selected record or list, with verified bytes for single blob-bearing records."""
        return self._execute("read", request_id, fields)

    def judge(self, *, request_id=None, **fields):
        """Append a judgment with its body, optional corrects_id and evidence."""
        return self._execute("judge", request_id, fields)

    def delete_checkpoint_state(self, *, request_id=None, **fields):
        """Release the retained state of checkpoint_id when no active run protects it."""
        return self._execute("delete_checkpoint_state", request_id, fields)
