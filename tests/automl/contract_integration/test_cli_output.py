import json
import subprocess
import sys


def test_checkpoint_export_failure_replays_accepted_read(workspace):
    run_id = workspace.start()
    workspace.wait(run_id)
    checkpoint_id = workspace.checkpoint(run_id)
    checkpoint = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id)
    digest = checkpoint.payload["state_digest"]

    def export(target, destination):
        return subprocess.run(
            [
                sys.executable, "-m", "automl", "--store", str(workspace.directory), "read",
                "--record", "checkpoint", "--checkpoint-id", str(target),
                "--request-id", "export", "--blob-dir", str(destination),
            ],
            capture_output=True, encoding="utf-8", timeout=15,
        )

    blocked = workspace.control / "blocked-export"
    collision = blocked / digest
    collision.mkdir(parents=True)

    missing = export(checkpoint_id + 1, blocked)
    assert (missing.returncode, missing.stdout) == (1, "")
    assert json.loads(missing.stderr)["code"] == "not_found"

    failed = export(checkpoint_id, blocked)
    assert (failed.returncode, failed.stdout) == (1, "")
    error = json.loads(failed.stderr)
    assert str(blocked) in error.pop("detail")
    assert error == {
        "code": "output_error", "acceptance": "accepted", "operation": "read",
        "request_id": "export", "result": checkpoint.payload,
    }
    assert list(blocked.iterdir()) == [collision]
    assert collision.is_dir()

    changed = export(checkpoint_id + 1, blocked)
    assert (changed.returncode, changed.stdout) == (1, "")
    assert json.loads(changed.stderr)["code"] == "request_conflict"

    destination = workspace.control / "export"
    replay = export(checkpoint_id, destination)
    assert (replay.returncode, replay.stderr) == (0, "")
    assert json.loads(replay.stdout) == checkpoint.payload
    assert (destination / digest).read_bytes() == checkpoint.blobs[digest]

    retained = workspace.directory / "blobs" / digest
    retained.write_bytes(b"damaged")
    damaged = export(checkpoint_id, destination)
    assert damaged.returncode == 1
    error = json.loads(damaged.stderr)
    assert (error["code"], error["acceptance"], error["request_id"]) == ("invalid_store", "accepted", "export")
    assert error["result"] == checkpoint.payload
    retained.write_bytes(checkpoint.blobs[digest])

    workspace.store.delete_checkpoint_state(checkpoint_id=checkpoint_id, request_id="delete")
    assert workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint_id).payload["state_digest"] is None
    after_deletion = workspace.control / "export-deleted"
    replay = export(checkpoint_id, after_deletion)
    assert (replay.returncode, replay.stderr) == (0, "")
    assert json.loads(replay.stdout) == checkpoint.payload
    assert not (after_deletion / digest).exists()
