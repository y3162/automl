"""Local transaction service for one Store's DuckDB file.

Only the owner process opens DuckDB. The caller keeps the filesystem locks
until it has finished using any blob or staged file from the transaction. The
owner also serializes writers so that a disconnected caller cannot race a
COMMIT still being processed in the owner.
"""

import fcntl
import marshal
import os
import socket
import stat
import struct
import subprocess
import sys
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path
from threading import Condition, Lock, Thread

from automl.paths import STORE_STAGING_PREFIX, store_path_digest, store_work_directory, sync_path

from .db_result import ROWS_PER_BATCH, Cursor
from .values import Error


STORE_FILENAME = "store.duckdb"
_IDLE_SECONDS = 30
_START_SECONDS = 10
_PROBE_SECONDS = 0.25
_POLL = 0.01
_OWNER_LOCK = "manager.lock"
_WRITER_LOCK = "transactions.lock"
_BLOBS_LOCK = "blobs.lock"
_FRAME = struct.Struct("!Q")
_CREDENTIALS = struct.Struct("3i")


class DatabaseError(Exception):
    """The server could not complete a database operation."""


class BusyError(DatabaseError):
    """Admission could not obtain a lock before the deadline."""


class IntegrityError(DatabaseError):
    """A record violates a database constraint."""


class UnavailableError(DatabaseError):
    """The client's session or the owner process became unavailable."""


_DRIVER_ERRORS = {cls.__name__: cls for cls in (DatabaseError, BusyError, IntegrityError, UnavailableError)}


def _remaining(deadline):
    return max(0, deadline - time.monotonic())


def _address(root):
    # Linux abstract sockets have no pathname length or stale-file problem.
    return f"\0automl-store-1-{os.geteuid()}-{store_path_digest(root)}"


def _peer(sock):
    pid, uid, _gid = _CREDENTIALS.unpack(sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _CREDENTIALS.size))
    if uid != os.geteuid():
        raise UnavailableError("The Store socket is owned by another user.")
    return pid


def _identity(path, *, missing_ok=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if not stat.S_ISREG(info.st_mode):
        raise Error("invalid_store", f"{path} must be a regular file.")
    return info.st_dev, info.st_ino


@contextmanager
def _lock(root, name, *, exclusive, deadline):
    directory = store_work_directory(root)
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        descriptor = os.open(directory / name, flags, 0o600)
    except FileNotFoundError:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(directory / name, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise Error("invalid_store", f"{directory / name} must be a regular file.")
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        while True:
            try:
                fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                delay = min(_POLL, _remaining(deadline))
                if delay <= 0:
                    raise BusyError(f"Timed out waiting for Store lock {name}.") from None
                time.sleep(delay)
        yield descriptor
    finally:
        # In the startup case the lock is still held by the inherited open
        # file description in the owner. LOCK_UN here would also unlock it.
        os.close(descriptor)


def _guards(stack, root, *, writer, exclusive_blobs, deadline):
    if writer:
        stack.enter_context(_lock(root, _WRITER_LOCK, exclusive=True, deadline=deadline))
    stack.enter_context(_lock(root, _BLOBS_LOCK, exclusive=exclusive_blobs, deadline=deadline))


def _plain_text_values(value):
    if isinstance(value, str):
        return str.__str__(value)
    if type(value) is tuple:
        return tuple(map(_plain_text_values, value))
    if type(value) is list:
        return [_plain_text_values(item) for item in value]
    if type(value) is dict:
        return {_plain_text_values(key): _plain_text_values(item) for key, item in value.items()}
    return value


class _Channel:
    def __init__(self, sock):
        self.socket = sock
        self.pid = _peer(sock)
        self.deadline = None

    def _limit(self):
        if self.deadline is not None:
            remaining = _remaining(self.deadline)
            if not remaining:
                raise TimeoutError
            self.socket.settimeout(remaining)

    def _timeout(self, error):
        self.close()
        raise BusyError("The Store manager did not respond within the observation budget.") from error

    def send(self, message):
        try:
            data = marshal.dumps(message, 4)
            self._limit()
            self.socket.sendall(_FRAME.pack(len(data)))
            self._limit()
            self.socket.sendall(data)
        except TimeoutError as error:
            self._timeout(error)
        except OSError as error:
            raise UnavailableError(f"The Store manager connection was lost ({error}).") from error

    def _read(self, size):
        data = bytearray(size)
        remaining = memoryview(data)
        while remaining:
            self._limit()
            count = self.socket.recv_into(remaining)
            if not count:
                raise EOFError
            remaining = remaining[count:]
        return data

    def receive(self):
        try:
            (size,) = _FRAME.unpack(self._read(_FRAME.size))
            return marshal.loads(self._read(size))
        except TimeoutError as error:
            self._timeout(error)
        except (OSError, EOFError, ValueError) as error:
            raise UnavailableError("The Store manager did not complete its reply.") from error

    def call(self, command, *args):
        request = (command, *args)
        try:
            self.send(request)
        except ValueError:
            # Public text fields accept str subclasses. Adapt them when
            # needed without traversing ordinary bulk parameter batches.
            try:
                self.send(_plain_text_values(request))
            except (RecursionError, TypeError, ValueError) as error:
                raise DatabaseError("The Store manager could not serialize a request value.") from error
        result_rows = None
        while True:
            reply = self.receive()
            if not isinstance(reply, tuple) or len(reply) != 2:
                raise UnavailableError("The Store manager sent an invalid response.")
            kind, payload = reply
            if kind != "rows" or command != "execute":
                break
            if result_rows is None:
                result_rows = deque()
            result_rows.extend(payload)
        if kind == "ok":
            if result_rows is not None:
                columns, rows, lastrowid, rowcount = payload
                result_rows.extend(rows)
                return columns, result_rows, lastrowid, rowcount
            return payload
        if kind == "store_error":
            raise Error(**payload)
        if kind in _DRIVER_ERRORS:
            raise _DRIVER_ERRORS[kind](payload)
        raise UnavailableError("The Store manager sent an unsupported response.")

    def close(self):
        self.socket.close()


def _try_connect(root):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(_POLL)
        sock.connect(_address(root))
        sock.settimeout(None)
        return _Channel(sock)
    except (ConnectionRefusedError, FileNotFoundError, BlockingIOError, TimeoutError):
        sock.close()
        return None
    except BaseException:
        sock.close()
        raise


def _start(root, lease):
    from .source import process_command, process_environment

    work = store_work_directory(root)
    descriptor = os.open(work / "manager.stderr", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as errors:
        process = subprocess.Popen(
            process_command("automl.experiment.manager", root, lease), env=process_environment(workspace=work),
            cwd=root.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
            start_new_session=True, pass_fds=(lease,),
        )
    Thread(target=process.wait, name=f"automl-store-manager-{process.pid}", daemon=True).start()
    return process


def _channel(root, deadline, *, start=True, rpc_deadline=None):
    process = None
    while True:
        if rpc_deadline is not None and not _remaining(rpc_deadline):
            raise BusyError("The Store manager was unavailable within the observation budget.")
        channel = _try_connect(root)
        if channel is not None:
            return channel
        if process is None:
            try:
                with _lock(root, _OWNER_LOCK, exclusive=True, deadline=time.monotonic()) as lease:
                    # An idle owner might have released its lease just before
                    # the attempted connection. The new owner inherits it.
                    channel = _try_connect(root)
                    if channel is not None or not start:
                        return channel
                    process = _start(root, lease)
                    deadline = max(deadline, time.monotonic() + _START_SECONDS)
                    if rpc_deadline is not None:
                        deadline = min(deadline, rpc_deadline)
            except BusyError:
                pass
        if process is not None and process.poll() is not None:
            detail = store_work_directory(root) / "manager.stderr"
            raise UnavailableError(f"The Store manager exited during startup. See {detail}.")
        delay = min(_POLL, _remaining(deadline))
        if delay <= 0:
            if process is None:
                raise BusyError("The Store owner is starting or unavailable on this machine.")
            raise UnavailableError("The Store manager did not start before the deadline.")
        time.sleep(delay)


class Connection:
    """A transaction and its caller-held file guards."""

    def __init__(self, channel, guards, database_identity):
        self._channel = channel
        self._guards = guards
        self.manager_pid = channel.pid
        self.database_identity = database_identity
        self.in_transaction = True
        self._failed_batch = False

    def _call(self, command, *args):
        if not self.in_transaction:
            raise DatabaseError("The Store transaction has finished.")
        if self._failed_batch and command != "rollback":
            raise DatabaseError("The Store transaction must be rolled back.")
        return self._channel.call(command, *args)

    def execute(self, sql, parameters=None):
        return Cursor(*self._call("execute", sql, parameters))

    def executemany(self, sql, rows):
        rows = iter(rows)
        sent = False
        count = 0
        try:
            while batch := list(islice(rows, ROWS_PER_BATCH)):
                sent = True
                _, _, _, written = self._call("executemany", sql, batch)
                count += written
            if not sent:
                return Cursor(*self._call("executemany", sql, []))
        except BaseException:
            # An iterator can raise after earlier batches reached DuckDB.
            # Even when the caller catches that exception, discard the write.
            self._failed_batch |= sent
            raise
        return Cursor((), (), None, count)

    def commit(self):
        self._call("commit")
        self.in_transaction = False

    def rollback(self):
        if self.in_transaction:
            self._call("rollback")
            self.in_transaction = False

    def close(self):
        self._channel.close()
        self._guards.close()
        self.in_transaction = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.commit()
        else:
            try:
                self.rollback()
            except (UnavailableError, BusyError):
                # Closing the socket also causes rollback. Preserve the
                # exception that aborted this transaction.
                pass


def connect(
    root, path, *, write, create=False, lock_timeout=60, exclusive_blobs=False, settle_write=False, rpc_deadline=None,
):
    root = Path(root).resolve()
    now = time.monotonic()
    deadline = now + lock_timeout
    if rpc_deadline is None and lock_timeout == 0:
        rpc_deadline = now + _PROBE_SECONDS
    if rpc_deadline is not None:
        deadline = min(deadline, rpc_deadline)
    writer = write or exclusive_blobs or settle_write
    with ExitStack() as stack:
        _guards(stack, root, writer=writer, exclusive_blobs=exclusive_blobs, deadline=deadline)
        while True:
            channel = _channel(root, deadline, rpc_deadline=rpc_deadline)
            channel.deadline = rpc_deadline if rpc_deadline is not None else (
                time.monotonic() + _remaining(deadline) + _PROBE_SECONDS
            )
            try:
                identity = channel.call("begin", str(path), write, create, writer, _remaining(deadline))
            except UnavailableError:
                channel.close()
                # A socket can still accept a connection as an idle or killed
                # owner exits. No transaction body ran before the BEGIN reply.
                if not _remaining(deadline) or (create and _identity(Path(path), missing_ok=True) is not None):
                    raise
                time.sleep(min(_POLL, _remaining(deadline)))
            except BaseException:
                channel.close()
                raise
            else:
                if rpc_deadline is None:
                    channel.deadline = None
                    channel.socket.settimeout(None)
                return Connection(channel, stack.pop_all(), identity)


def _maintenance(root, command, *, lock_timeout, start, retire, arguments=()):
    root = Path(root).resolve()
    deadline = time.monotonic() + lock_timeout
    with ExitStack() as stack:
        _guards(stack, root, writer=True, exclusive_blobs=True, deadline=deadline)
        while True:
            channel = _channel(root, deadline, start=start)
            if channel is None:
                return
            channel.deadline = time.monotonic() + _remaining(deadline) + _PROBE_SECONDS
            try:
                channel.call(command, _remaining(deadline), retire, *arguments)
                break
            except UnavailableError:
                # Checkpointing is safe to repeat while the file gates still
                # exclude other Store transactions.
                if not _remaining(deadline):
                    raise
                time.sleep(min(_POLL, _remaining(deadline)))
            finally:
                channel.close()
        if retire:
            # Wait for the process to close the listener and release its lease
            # while our file gates still keep new clients out.
            with _lock(root, _OWNER_LOCK, exclusive=True, deadline=deadline):
                pass


def checkpoint(root, path, *, lock_timeout=60, expected_identity=None, close_owner=True, require_inactive=False):
    """Recover and flush the canonical database under the Store's file gates."""
    _maintenance(root, "checkpoint", lock_timeout=lock_timeout, start=True, retire=close_owner,
                 arguments=(str(path), expected_identity, require_inactive))


def shutdown(root, *, lock_timeout=60):
    """Retire an existing owner without opening or creating a database."""
    if store_work_directory(root).is_dir():
        _maintenance(root, "shutdown", lock_timeout=lock_timeout, start=False, retire=True)


@contextmanager
def _admit_writer(lock, required, deadline):
    if required and not lock.acquire(timeout=_remaining(deadline)):
        raise BusyError("Timed out waiting for the previous writer's transaction to finish.")
    try:
        yield
    finally:
        if required:
            lock.release()


class _Owner:
    def __init__(self, root, open_database, backend):
        self.root = root
        self.path = root / STORE_FILENAME
        self.temp_directory = store_work_directory(root) / "manager-spill"
        self.open_database = open_database
        self.backend = backend
        self.writer = Lock()
        self.condition = Condition()
        self.native = None
        self.identity = None
        self.read_only = True
        self.upgrading = False
        self.sessions = 0
        self.clients = 0
        self.last_client = time.monotonic()
        self.retiring = False

    def _unchanged(self):
        try:
            if self.identity == _identity(self.path):
                return
        except (Error, OSError):
            pass
        # Forking another owner is safe after our lease releases. Skip native
        # finalizers, which may use the pathname now occupied by another file.
        print("Store database was moved or replaced under a running manager.", file=sys.stderr, flush=True)
        os._exit(1)

    def _open(self, write):
        from .database import _validate_catalog, wal_paths

        identity = _identity(self.path)
        journal = [path for path in wal_paths(self.path) if _identity(path, missing_ok=True) is not None]
        # Validate using a true read-only open before recovering or modifying
        # the canonical file. DuckDB can observe a committed WAL read-only.
        inspected = self.open_database(self.path, temp_directory=self.temp_directory, read_only=True)
        try:
            _validate_catalog(inspected)
            if identity != _identity(self.path):
                raise Error("invalid_store", "The Store database was replaced while opening it.")
            writable = os.access(self.path, os.W_OK) and os.access(self.path.parent, os.W_OK)
            if write or (not journal and writable):
                inspected.close()
                inspected = self.open_database(self.path, temp_directory=self.temp_directory)
                read_only = False
            else:
                read_only = True
            self.native, self.identity, self.read_only = inspected, identity, read_only
            self._unchanged()
        except BaseException:
            inspected.close()
            raise

    def _wait(self, predicate, deadline):
        if not self.condition.wait_for(predicate, timeout=_remaining(deadline)):
            raise BusyError("Timed out waiting for Store snapshots to finish.")

    @contextmanager
    def _cursor(self, write, deadline):
        with self.condition:
            self._wait(lambda: not self.upgrading, deadline)
            if self.native is None:
                self._open(write)
            else:
                self._unchanged()
            if write and self.read_only:
                self.upgrading = True
                try:
                    self._wait(lambda: self.sessions == 0, deadline)
                    self._close_database()
                    self._open(write=True)
                finally:
                    self.upgrading = False
                    self.condition.notify_all()
            cursor = self.native.cursor()
            identity = self.identity
            self.sessions += 1
        try:
            yield cursor, identity
        finally:
            try:
                cursor.close()
            finally:
                with self.condition:
                    self.sessions -= 1
                    self.condition.notify_all()

    @contextmanager
    def _staged(self, path):
        if (path.name != STORE_FILENAME or not path.parent.name.startswith(STORE_STAGING_PREFIX)
                or path.parent.parent not in (self.root, self.root.parent)
                or path.parent.is_symlink() or _identity(path, missing_ok=True) is not None):
            raise Error("invalid_store", "The staging database path is invalid.")
        raw = self.open_database(path, temp_directory=self.temp_directory)
        try:
            yield raw, _identity(path)
        finally:
            raw.close()

    def _transaction(self, channel, path, write, create, writer, timeout):
        deadline = time.monotonic() + timeout
        path = Path(path)
        if (create and not write) or (write and not writer) or (not create and path != self.path):
            raise DatabaseError("Invalid Store transaction admission.")
        with _admit_writer(self.writer, writer, deadline):
            context = self._staged(path) if create else self._cursor(write, deadline)
            with context as (raw, identity):
                db = self.backend(raw)
                raw.execute("BEGIN TRANSACTION" if write else "BEGIN TRANSACTION READ ONLY")
                channel.send(("ok", identity))
                self._statements(channel, db, write, create)
                if create:
                    raw.execute("CHECKPOINT")
            if write:
                # DuckDB synchronizes its files before COMMIT returns. Persist
                # the WAL directory entry too, including its first creation
                # after a checkpoint.
                sync_path(path.parent)
        channel.send(("ok", None))

    def _statements(self, channel, db, write, create):
        while True:
            command, *arguments = channel.receive()
            if command == "commit":
                if write and not create:
                    self._unchanged()
                db.commit()
                return
            if command == "rollback":
                db.rollback()
                return
            if command == "execute":
                _respond(channel, db.execute, write, *arguments,
                         send_rows=lambda rows: channel.send(("rows", rows)))
            elif command == "executemany":
                _respond(channel, db.executemany, write, *arguments)
            else:
                raise DatabaseError("Invalid Store transaction command.")

    def _close_database(self, *, checkpoint=False):
        if self.native is not None:
            self._unchanged()
            if checkpoint and not self.read_only:
                self.native.execute("CHECKPOINT")
            self.native.close()
            self.native = None
            if not self.read_only:
                sync_path(self.root)

    def _maintain(self, command, timeout, retire, *arguments):
        from .database import wal_paths

        deadline = time.monotonic() + timeout
        with _admit_writer(self.writer, True, deadline), self.condition:
            self._wait(lambda: self.sessions == 0, deadline)
            if command == "checkpoint":
                path, expected_identity, require_inactive = arguments
                if Path(path) != self.path:
                    raise DatabaseError("Only the canonical Store database may be checkpointed.")
                if expected_identity is not None and expected_identity != _identity(self.path):
                    raise Error("invalid_store", "The Store database was replaced before checkpointing.")
                if self.native is None or self.read_only:
                    self._close_database()
                    self._open(write=True)
                if require_inactive and self.native.execute(
                    "SELECT id FROM runs WHERE state NOT IN ('succeeded','failed','interrupted') LIMIT 1"
                ).fetchone() is not None:
                    raise Error("store_busy", "The Store has a run that has not reached a terminal state.")
            self._close_database(checkpoint=True)
            if command == "checkpoint":
                sync_path(self.path)
                sync_path(self.root)
                if any(_identity(path, missing_ok=True) is not None for path in wal_paths(self.path)):
                    raise Error("invalid_store", "The checkpointed DuckDB Store still has WAL files.")
            self.retiring = retire

    def handle(self, sock):
        try:
            with sock:
                channel = _Channel(sock)
                command, *arguments = channel.receive()
                if command == "begin":
                    _respond(channel, self._transaction, channel, *arguments, send_result=False)
                elif command in ("checkpoint", "shutdown"):
                    _respond(channel, self._maintain, command, *arguments)
        except UnavailableError:
            # A disconnected session releases its cursor, rolling back any
            # open transaction before admitting another writer.
            pass
        finally:
            with self.condition:
                self.clients -= 1
                self.last_client = time.monotonic()

    def serve(self, listener):
        listener.settimeout(0.1)
        try:
            while True:
                with self.condition:
                    if self.clients == 0 and (self.retiring or time.monotonic() - self.last_client >= _IDLE_SECONDS):
                        break
                try:
                    sock, _address = listener.accept()
                except TimeoutError:
                    continue
                with self.condition:
                    if self.retiring:
                        sock.close()
                        continue
                    self.clients += 1
                Thread(target=self.handle, args=(sock,), daemon=True).start()
        finally:
            self._close_database()


def _respond(channel, action, *arguments, send_result=True, **options):
    import _duckdb

    try:
        result = action(*arguments, **options)
    except Error as error:
        channel.send(("store_error", error.as_dict()))
    except UnavailableError:
        raise
    except DatabaseError as error:
        channel.send((type(error).__name__, str(error)))
    except _duckdb.ConstraintException as error:
        channel.send(("IntegrityError", str(error)))
    except (_duckdb.Error, OSError) as error:
        channel.send(("DatabaseError", str(error)))
    else:
        if send_result:
            channel.send(("ok", result))


def _serve(root, lease):
    from .duckdb_backend import Backend, open_database

    # This descriptor was locked before spawning. Keep it until the listener
    # and the last native handle have closed, including on startup failure.
    try:
        os.set_inheritable(lease, False)
        info = os.fstat(lease)
        if _identity(store_work_directory(root) / _OWNER_LOCK) != (info.st_dev, info.st_ino):
            raise DatabaseError("The Store owner lease changed during startup.")
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(_address(root))
            listener.listen()
            _Owner(root, open_database, Backend).serve(listener)
    finally:
        os.close(lease)


if __name__ == "__main__":
    _serve(Path(sys.argv[1]), int(sys.argv[2]))
