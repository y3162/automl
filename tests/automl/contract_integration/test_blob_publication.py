import json
import subprocess
import sys
from hashlib import sha256

import pytest

from automl.experiment import source

from .support import training


_WRITER_WITH_CHECKPOINT_FAULT = r"""
import errno
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from automl.experiment import database, writer

store_dir, run_id, launch_id, ready_fd, control, digest, size = sys.argv[1:]
control = Path(control)
real_place = database._place_blob
real_fsync = os.fsync


def place(path, directory, filename):
    if filename != digest or not (control / "storage-fault").exists():
        return real_place(path, directory, filename)
    real_sync = database.sync_path

    def sync(folder):
        if folder == directory:
            with (control / "sync-attempts").open("a") as stream:
                stream.write("checkpoint directory sync\n")
            raise OSError(errno.EIO, "checkpoint directory sync fault")
        real_sync(folder)

    with patch.object(database, "sync_path", sync):
        return real_place(path, directory, filename)


def fsync(fd):
    if os.fstat(fd).st_size == int(size) and (control / "storage-gate").exists():
        path = Path(f"/proc/self/fd/{fd}")
        if path.is_file() and path.resolve().parent != Path(store_dir) and path.resolve().is_relative_to(store_dir):
            (control / "checkpoint-sync.entered").write_text("{}")
            deadline = time.monotonic() + 20
            while not (control / "checkpoint-sync.release").exists():
                if time.monotonic() >= deadline:
                    raise RuntimeError("Checkpoint synchronization gate timed out")
                time.sleep(.01)
    real_fsync(fd)


with patch.object(database, "_place_blob", place), patch.object(os, "fsync", fsync):
    writer.main(store_dir, int(run_id), launch_id, int(ready_fd))
"""


def _instrument_writer(workspace, monkeypatch, state):
    original_command = source.process_command
    digest = sha256(state.encode()).hexdigest()

    def command(module, *args):
        if module == "automl.experiment.writer":
            return [sys.executable, "-u", "-S", "-P", "-c", _WRITER_WITH_CHECKPOINT_FAULT,
                    *map(str, args), str(workspace.control), digest, str(len(state.encode()))]
        return original_command(module, *args)

    monkeypatch.setattr(source, "process_command", command)
    return digest


def test_state_retry_synchronizes_an_orphan_before_kept_reference(workspace, monkeypatch):
    state = "state from checkpoint retry"
    digest = _instrument_writer(workspace, monkeypatch, state)
    fault = workspace.control / "storage-fault"
    fault.touch()
    for _ in range(2):
        run_id = workspace.start(components=training({"state": state}))
        workspace.wait(run_id, state="failed")
        assert workspace.reader.read(record="checkpoints", run_id=run_id).payload["checkpoints"] == []
        assert (workspace.directory / "blobs" / digest).read_bytes() == state.encode()
    assert (workspace.control / "sync-attempts").read_text().splitlines() == ["checkpoint directory sync"] * 2

    fault.unlink()
    run_id = workspace.start(components=training({"state": state}))
    workspace.wait(run_id)
    result = workspace.reader.read(record="checkpoint", checkpoint_id=workspace.checkpoint(run_id))
    assert result.payload["state_digest"] == digest
    assert result.blobs == {digest: state.encode()}


def test_unrelated_cli_write_commits_during_checkpoint_preparation(workspace, monkeypatch):
    state = "test state sync outside write lock" * 4096
    digest = _instrument_writer(workspace, monkeypatch, state)
    (workspace.control / "storage-gate").touch()
    run_id = workspace.start(components=training({"state": state}))
    workspace.entered("checkpoint-sync", run_id=run_id)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "automl", "--store", str(workspace.directory), "--request-id", "parallel",
             "judge", "--body", "Checkpoint still preparing"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        assert json.loads(result.stdout) == {"judgment_id": 1}
        assert workspace.reader.read(record="checkpoints", run_id=run_id).payload["checkpoints"] == []
    finally:
        workspace.release("checkpoint-sync")
    workspace.wait(run_id)
    result = workspace.reader.read(record="checkpoint", checkpoint_id=workspace.checkpoint(run_id))
    assert result.blobs == {digest: state.encode()}


@pytest.mark.parametrize("case", ["missing", "corrupt", "deleted"])
def test_retry_of_checkpoint_compares_retained_state(workspace, case):
    run_id = workspace.start(components=training({"gate": "before-retry", "replay_checkpoint": True}))
    workspace.entered("before-retry", run_id=run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    result = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    digest = result.payload["state_digest"]
    target = workspace.directory / "blobs" / digest
    if case == "missing":
        target.unlink()
    elif case == "corrupt":
        target.write_bytes(b"corrupt")
    else:
        workspace.store.delete_checkpoint_state(request_id="remove-before-retry", checkpoint_id=checkpoint_id)

    workspace.release("before-retry")
    final = workspace.wait(run_id, state="succeeded" if case == "deleted" else "failed")
    if case != "deleted":
        stage, = final["stages"]
        assert f"Retained blob {digest}" in stage["reason"]
    checkpoints = workspace.reader.read(record="checkpoints", run_id=run_id).payload["checkpoints"]
    assert len(checkpoints) == 1
    assert checkpoints[0]["checkpoint_id"] == checkpoint_id
    assert checkpoints[0]["state_digest"] == (None if case == "deleted" else digest)
    if case == "corrupt":
        assert target.read_bytes() == b"corrupt"
    else:
        assert not target.exists()
