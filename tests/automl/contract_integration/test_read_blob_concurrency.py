import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from automl.experiment import database


@pytest.mark.parametrize("mode", ["read_only", "first_receipt", "replay"])
def test_read_blob_rechecks_retention_without_holding_up_writes(workspace, monkeypatch, mode):
    run_id = workspace.start()
    workspace.wait(run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    selection = {"record": "checkpoint", "checkpoint_id": checkpoint_id}
    if mode == "read_only":
        reader = workspace.reader
    else:
        reader = workspace.store
        selection["request_id"] = "saved-read"
    receipt = reader.read(**selection) if mode == "replay" else None
    original = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    digest = original.payload["state_digest"]
    assert original.blobs == {digest: b"checkpoint state"}

    entered, release = Event(), Event()
    open_blob = database._open_blob

    def gated_open(folder, filename):
        if filename == digest and not entered.is_set():
            entered.set()
            assert release.wait(25), "The reader's retained state check was not released."
        return open_blob(folder, filename)

    monkeypatch.setattr(database, "_open_blob", gated_open)
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(reader.read, **selection)
        try:
            assert entered.wait(10), "The reader did not reach the retained state check."
            judge = subprocess.run(
                [sys.executable, "-m", "automl", "--store", str(workspace.directory), "--request-id",
                 "concurrent-judgment", "judge", "--body", "Read is accessing retained state"],
                capture_output=True, text=True, check=True, timeout=10,
            )
            assert json.loads(judge.stdout) == {"judgment_id": 1}
            delete = pool.submit(
                workspace.store.delete_checkpoint_state, request_id="concurrent-deletion",
                checkpoint_id=checkpoint_id,
            )
            assert delete.result(timeout=10).payload == {"checkpoint_id": checkpoint_id}
        finally:
            release.set()
        result = read.result(timeout=10)

    assert not (workspace.directory / "blobs" / digest).exists()
    current = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    assert current.payload == {**original.payload, "state_digest": None}
    assert current.blobs == {}
    if receipt is None:
        assert result == current
    else:
        assert result.payload == receipt.payload == original.payload
        assert result.blobs == {digest: None}
    assert reader.read(**selection) == result
