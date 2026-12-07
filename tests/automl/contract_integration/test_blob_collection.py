import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from automl.experiment import Error
from automl.experiment.database import Database

from .support import training


def _save(workspace, state):
    run_id = workspace.start(components=training({"state": state}))
    workspace.wait(run_id)
    return workspace.checkpoint(run_id)


def _stop_after_deletion_commit(workspace, checkpoint_id):
    process = subprocess.run(
        [
            sys.executable, "-c",
            """
import os
import sys

from automl.experiment import Store
from automl.experiment.database import Database

def stop_before_collection(self, digest):
    os._exit(49)

Database.collect_blob = stop_before_collection
Store(sys.argv[1]).delete_checkpoint_state(request_id="remove", checkpoint_id=int(sys.argv[2]))
""",
            str(workspace.directory), str(checkpoint_id),
        ],
        capture_output=True, timeout=30,
    )
    assert process.returncode == 49, process.stderr.decode()


@pytest.mark.parametrize("retry", ["same_request", "later_deletion"])
def test_deletion_resumes_collection_after_client_exits(workspace, retry):
    state = "state left behind by deletion"
    checkpoint_id = _save(workspace, state)
    original = workspace.store.read(
        record="checkpoint", checkpoint_id=checkpoint_id, request_id="before-deletion",
    )
    digest = original.payload["state_digest"]
    blob = workspace.directory / "blobs" / digest
    assert original.blobs == {digest: state.encode()}

    _stop_after_deletion_commit(workspace, checkpoint_id)

    fresh = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    assert fresh.payload == {**original.payload, "state_digest": None}
    replay = workspace.store.read(
        record="checkpoint", checkpoint_id=checkpoint_id, request_id="before-deletion",
    )
    assert replay.payload == original.payload
    assert replay.blobs == {digest: None}
    assert blob.read_bytes() == state.encode()

    if retry == "same_request":
        result = workspace.store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id)
        assert result.payload == {"checkpoint_id": checkpoint_id}
    else:
        other = _save(workspace, "state of a later checkpoint")
        other_state = workspace.reader.read(record="checkpoint", checkpoint_id=other).payload["state_digest"]
        result = workspace.store.delete_checkpoint_state(request_id="remove-later", checkpoint_id=other)
        assert result.payload == {"checkpoint_id": other}
        assert not (workspace.directory / "blobs" / other_state).exists()
    assert not blob.exists()


def test_pending_collection_rechecks_new_retaining_reference(workspace):
    state = "state published again before collection"
    first = _save(workspace, state)
    digest = workspace.reader.read(record="checkpoint", checkpoint_id=first).payload["state_digest"]
    blob = workspace.directory / "blobs" / digest
    _stop_after_deletion_commit(workspace, first)

    second = _save(workspace, state)
    assert workspace.store.delete_checkpoint_state(request_id="remove", checkpoint_id=first).payload == {
        "checkpoint_id": first,
    }
    retained = workspace.reader.read(record="checkpoint", checkpoint_id=second)
    assert retained.payload["state_digest"] == digest
    assert retained.blobs == {digest: state.encode()}
    assert blob.read_bytes() == state.encode()

    workspace.store.delete_checkpoint_state(request_id="remove-second", checkpoint_id=second)
    assert not blob.exists()


def test_directory_sync_failure_keeps_accepted_deletion_retriable(workspace, monkeypatch):
    checkpoint_id = _save(workspace, "state removed before directory sync")
    digest = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"]
    blob_directory = (workspace.directory / "blobs").resolve()
    blob = blob_directory / digest
    fsync = os.fsync
    collect_blob = Database.collect_blob
    attempts = []

    def inject_fsync(descriptor):
        if Path(f"/proc/self/fd/{descriptor}").resolve() == blob_directory:
            attempts.append(blob.exists())
            if len(attempts) == 1:
                raise OSError(errno.EIO, "injected blob directory sync failure")
        fsync(descriptor)

    def collect_with_injection(database, digest):
        with monkeypatch.context() as collection:
            collection.setattr(os, "fsync", inject_fsync)
            collect_blob(database, digest)

    monkeypatch.setattr(Database, "collect_blob", collect_with_injection)
    with pytest.raises(Error) as caught:
        workspace.store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id)
    error = caught.value.as_dict()
    assert error["code"] == "blob_collection_failed"
    assert error["acceptance"] == "accepted"
    assert error["operation"] == "delete_checkpoint_state"
    assert error["request_id"] == "remove"
    assert error["result"] == {"checkpoint_id": checkpoint_id}
    assert not blob.exists()
    assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"] is None

    for _ in range(2):
        result = workspace.store.delete_checkpoint_state(request_id="remove", checkpoint_id=checkpoint_id)
        assert result.payload == error["result"]
    assert attempts == [False, False]


def test_failing_collection_candidate_does_not_block_another(workspace, monkeypatch):
    files = []
    for state in ("failed collection", "independent collection"):
        checkpoint_id = _save(workspace, state)
        retained = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
        files.append((retained.payload["state_digest"], checkpoint_id))
    # The failing digest is visited first in the collection queue.
    (failing_digest, failing_id), (other_digest, other_id) = sorted(files)
    real_unlink = os.unlink

    def unlink(path, *, dir_fd=None):
        if dir_fd is not None and path == failing_digest:
            raise OSError(errno.EIO, "cannot unlink this blob")
        real_unlink(path, dir_fd=dir_fd)

    with monkeypatch.context() as fault:
        fault.setattr(os, "unlink", unlink)
        for checkpoint_id in (failing_id, other_id):
            with pytest.raises(Error) as raised:
                workspace.store.delete_checkpoint_state(request_id=f"remove-{checkpoint_id}", checkpoint_id=checkpoint_id)
            assert raised.value.code == "blob_collection_failed"
            assert raised.value.acceptance == "accepted"
            assert raised.value.result == {"checkpoint_id": checkpoint_id}
            assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"] is None
        assert (workspace.directory / "blobs" / failing_digest).exists()
        assert not (workspace.directory / "blobs" / other_digest).exists()

    workspace.store.delete_checkpoint_state(request_id=f"remove-{failing_id}", checkpoint_id=failing_id)
    assert not (workspace.directory / "blobs" / failing_digest).exists()
