import json
import subprocess
import sys


def test_stdout_failure_reports_receipt_and_replays_judgment(tmp_path):
    command = [sys.executable, "-m", "automl", "--store", str(tmp_path / "store")]
    judge = ["judge", "--request-id", "decision", "--body", "keep this checkpoint"]

    def failed_output(args):
        with open("/dev/full", "wb") as sink:
            process = subprocess.run(command + args, stdout=sink, stderr=subprocess.PIPE, timeout=15)
        assert process.returncode == 1
        error = json.loads(process.stderr)
        assert error["code"] == "output_error"
        assert "standard output" in error["detail"]
        return error

    error = failed_output(judge)
    assert (error["acceptance"], error["operation"], error["request_id"]) == ("accepted", "judge", "decision")
    replay = subprocess.check_output(command + judge, timeout=15)
    assert json.loads(replay) == error["result"] == {"judgment_id": 1}

    read = ["read", "--record", "judgments", "--read-only", "--request-id", "view"]
    error = failed_output(read)
    assert error["acceptance"] == "unrecorded"
    assert error["operation"] == "read"
    assert "request_id" not in error
    assert json.loads(subprocess.check_output(command + read, timeout=15)) == error["result"]
    assert [row["judgment_id"] for row in error["result"]["judgments"]] == [1]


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
