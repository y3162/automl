"""Check the retained input and the evaluation transition with detached processes."""

import json
import subprocess
import sys
from hashlib import sha256

import pytest

from automl.experiment import source

from .support import evaluator, training


_WRITER_GATE = r"""
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from automl.experiment import database, writer

store, run, launch, ready, control, wanted = sys.argv[1:]
control = Path(control)
real_open = database._open_blob

@contextmanager
def gate(directory, digest):
    with real_open(directory, digest) as stream:
        flag = control / "state-check.entered"
        if digest == wanted and not flag.exists():
            temporary = flag.with_suffix(".tmp")
            temporary.write_text(json.dumps({"pid": os.getpid()}))
            temporary.replace(flag)
            deadline = time.monotonic() + 20
            while not (control / "state-check.release").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("State check did not resume")
                time.sleep(.02)
        yield stream

database._open_blob = gate
writer.main(store, int(run), launch, int(ready))
"""


@pytest.mark.parametrize("post_training", [False, True], ids=["internal", "post-training"])
def test_checkpoint_selection_rechecks_retention_after_unlocked_verification(workspace, monkeypatch, post_training):
    state = "checkpoint for an evaluation transition"
    digest = sha256(state.encode()).hexdigest()
    process_command = source.process_command

    def instrument(module, *args):
        command = process_command(module, *args)
        if module == "automl.experiment.writer":
            return [*command[:4], "-c", _WRITER_GATE, *map(str, args), str(workspace.control), digest]
        return command

    monkeypatch.setattr(source, "process_command", instrument)
    if post_training:
        plan = "train_then_evaluate"
        components = training({"state": state, "select": ["score"]}, evaluator("score", measure=True))
    else:
        plan = "train"
        components = training({"state": state, "verify": True})

    def cli(*args):
        result = subprocess.run(
            [sys.executable, "-m", "automl", "--store", str(workspace.directory), *map(str, args)],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return json.loads(result.stdout)

    run_id = workspace.start(plan=plan, components=components)
    try:
        workspace.entered("state-check", run_id=run_id)
        checkpoint = workspace.checkpoint(run_id)
        assert workspace.reader.read(record="evaluations", run_id=run_id).payload == {"evaluations": []}
        assert cli("judge", "--request-id", "judge-during-verification", "--body", "Independent request") == {
            "judgment_id": 1,
        }
        assert cli("delete-checkpoint-state", "--checkpoint-id", checkpoint, "--request-id", "remove-input") == {
            "checkpoint_id": checkpoint,
        }
    finally:
        workspace.release("state-check")

    result = workspace.wait(run_id, state="failed")
    assert result["stages"][0] == {
        "kind": "train", "state": "failed", "reason": f"Checkpoint {checkpoint} no longer has retained state.",
    }
    if post_training:
        assert result["stages"][1] == {"kind": "evaluate", "state": "skipped"}
    assert workspace.reader.read(record="evaluations", run_id=run_id).payload == {"evaluations": []}
    retained = workspace.reader.read(record="checkpoint", checkpoint_id=checkpoint)
    assert retained.payload["state_digest"] is None
    assert retained.payload["original_state_digest"] == digest
    assert retained.blobs == {}
