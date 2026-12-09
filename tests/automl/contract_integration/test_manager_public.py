"""Exercise one Store manager across real CLI clients and run processes."""

import json
import os
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment.database import Database

from .conftest import Workspace
from .support import process_is_live, rejected, training


def _command(directory, *arguments):
    return [sys.executable, "-m", "automl", "--store", str(directory), *map(str, arguments)]


def _result(directory, *arguments):
    completed = subprocess.run(
        _command(directory, *arguments), check=True, capture_output=True, text=True, timeout=20,
    )
    assert completed.stderr == ""
    return json.loads(completed.stdout)


def test_concurrent_cli_runs_share_one_owner_and_keep_other_store_independent(workspace, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(workspace.directory, target_is_directory=True)
    independent_project = tmp_path / "independent"
    independent_project.mkdir()

    with ExitStack() as resources:
        independent_dir = resources.enter_context(TemporaryDirectory(
            prefix="independent-", dir=workspace.directory.parent,
        ))
        independent = Workspace(independent_project, Path(independent_dir))
        resources.callback(independent.close)
        starts = [
            (workspace, workspace.directory, "same-request", "first"),
            (workspace, alias, "second-request", "second"),
            (independent, independent.directory, "same-request", "other"),
        ]
        clients = []
        for case, directory, request_id, gate in starts:
            command = _command(
                directory, "start", "--plan", "train", "--request-id", request_id,
                "--components", json.dumps(training({"gate": gate, "cooperative": True, "state": gate})),
                "--external-corpora", json.dumps(case.start_args()["external_corpora"]),
            )
            client = resources.enter_context(subprocess.Popen(
                command, cwd=case.project, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
            resources.callback(client.kill)
            clients.append(client)

        run_ids = []
        for client in clients:
            output, error = client.communicate(timeout=25)
            assert (client.returncode, error) == (0, "")
            run_ids.append(json.loads(output)["run_id"])
        first, second, other = run_ids
        assert sorted((first, second)) == [1, 2]
        assert other == 1
        for (case, _, _, gate), run_id in zip(starts, run_ids, strict=True):
            case.entered(gate, run_id=run_id)

        with (
            Database(workspace.directory).transaction() as original,
            Database(alias).transaction() as aliased,
            Database(independent.directory).transaction() as separate,
        ):
            assert original.manager_pid == aliased.manager_pid != separate.manager_pid
            assert original.project_id == aliased.project_id != separate.project_id
            shared_pid, separate_pid = original.manager_pid, separate.manager_pid

        os.kill(shared_pid, signal.SIGKILL)
        with Database(alias).transaction() as replacement:
            assert replacement.manager_pid != shared_pid
        with Database(independent.directory).transaction() as separate:
            assert separate.manager_pid == separate_pid

        listed = _result(alias, "read", "--record", "runs", "--read-only")["runs"]
        assert [(row["run_id"], row["state"]) for row in listed] == [(1, "running"), (2, "running")]
        for run_id in (first, second):
            status = _result(alias, "status", "--read-only", "--run-id", run_id)
            assert status == workspace.reader.status(run_id=run_id).payload
            page = _result(alias, "read", "--record", "usages", "--run-id", run_id, "--process", 0, "--limit", 1)
            assert [(row["process"], row["position"]) for row in page["usages"]] == [(0, 1)]
            assert page["page"] == {"through": 2, "next_after": 1}
        stop = _result(alias, "stop", "--run-id", first, "--request-id", "stop")
        assert stop == workspace.store.stop(run_id=first, request_id="stop").payload
        assert workspace.wait(first, state="interrupted")["stop_request_id"] == "stop"
        assert workspace.reader.status(run_id=second).payload["stop_request_id"] is None
        assert independent.reader.status(run_id=other).payload["stop_request_id"] is None

        workspace.release("second")
        independent.release("other")
        workspace.wait(second)
        independent.wait(other)
        for case, run_id, expected in ((workspace, second, b"second"), (independent, other, b"other")):
            saved = case.reader.read(record="checkpoint", checkpoint_id=case.checkpoint(run_id))
            assert saved.blobs == {saved.payload["state_digest"]: expected}
            assert [(extent["process"], extent["end_position"])
                    for extent in saved.payload["checkpoint_extents"]] == [(0, 1), (2, 1)]


_LOST_CLIENT = """
import os
import select
import signal
import sys
from pathlib import Path

from automl.cli import main
from automl.experiment.manager import Connection

phase, marker, *arguments = sys.argv[1:]
rpc = Connection._call


def transaction_boundary(self, command, *args):
    if command == 'commit' and self.writable:
        if phase == 'after':
            self._channel.send((command, *args))
            # Stop after the owner writes its reply, before the client reads it.
            readable, _, _ = select.select([self._channel.socket], [], [], 15)
            assert readable, "The owner did not finish the commit"
        Path(marker).write_text(str(self.manager_pid))
        os.kill(self.manager_pid, signal.SIGKILL)
        os._exit(88)
    return rpc(self, command, *args)


Connection._call = transaction_boundary
raise SystemExit(main(arguments))
"""


@pytest.mark.parametrize("phase", ["before", "after"])
def test_cli_retries_after_client_and_owner_disappear_at_commit(workspace, tmp_path, phase):
    existing = workspace.store.judge(request_id="baseline", body="original judgment").payload
    next_id = existing["judgment_id"] + 1
    marker = tmp_path / "killed-manager"
    body = "judgment with lost response"
    arguments = ("judge", "--request-id", "retry", "--body", body)
    stopped = subprocess.run(
        [sys.executable, "-c", _LOST_CLIENT, phase, str(marker), "--store", str(workspace.directory), *arguments],
        capture_output=True, text=True, timeout=25,
    )
    assert (stopped.returncode, stopped.stdout, stopped.stderr) == (88, "", "")
    retired = int(marker.read_text())
    with Database(workspace.directory).transaction() as db:
        assert db.manager_pid != retired
    assert not process_is_live(retired)

    before_retry = workspace.reader.read(record="judgments").payload["judgments"]
    expected_before = [existing["judgment_id"]] if phase == "before" else [existing["judgment_id"], next_id]
    assert [row["judgment_id"] for row in before_retry] == expected_before
    assert _result(workspace.directory, *arguments) == {"judgment_id": next_id}
    assert workspace.store.judge(request_id="retry", body=body).payload == {"judgment_id": next_id}
    with rejected("request_conflict"):
        workspace.store.judge(request_id="retry", body="different judgment")
    confirmed = workspace.reader.read(record="judgments").payload["judgments"]
    assert [(row["judgment_id"], row["body"]) for row in confirmed] == [
        (existing["judgment_id"], "original judgment"), (next_id, body),
    ]
