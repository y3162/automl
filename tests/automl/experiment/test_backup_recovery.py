"""Exercise external backup points and a scoped administrative branch release."""

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Experiment, ExperimentError


PROJECT = Path(__file__).resolve().parents[3]
CONFIG = "tests/examples/xor/legacy/inline.yaml"


@pytest.fixture
def store_area():
    mock = PROJECT / "data/mock"
    base = mock / "store"
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base, prefix="backup-recovery-") as directory:
        path = Path(directory)
        try:
            yield path
        finally:
            shutil.rmtree(mock / "work" / path.name, ignore_errors=True)


def cli(cwd, root, *args, exit_code=0, reader=PROJECT / "src"):
    completed = subprocess.run(
        [sys.executable, "-P", "-m", "automl.legacy_cli", "--root", str(root), *map(str, args)],
        cwd=cwd, env={**os.environ, "PYTHONPATH": str(reader)},
        capture_output=True, text=True, timeout=90,
    )
    assert completed.returncode == exit_code, (completed.stdout, completed.stderr)
    return json.loads(completed.stdout or completed.stderr)


def finished_training(experiment, branch):
    run = experiment.start(branch, CONFIG)
    status = experiment.wait(run, timeout=60)
    assert status["status"] == "succeeded", (status["stage_reasons"], status["error"])
    return run


def test_backup_of_live_wal_reader_checks_independent_expected_point(tmp_path, store_area):
    experiment = Experiment(store_area / "original", source=PROJECT)
    branch = experiment.branch()
    old_bundle, new_bundle = store_area / "old", store_area / "new"
    old = experiment.backup(old_bundle, quiescent=True)
    with closing(sqlite3.connect(experiment.store.path)) as reader:
        assert reader.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM runs").fetchone() == (0,)
        run = finished_training(experiment, branch)
        assert Path(str(experiment.store.path) + "-wal").stat().st_size > 0
        saved_history = experiment.history(run)
        new = cli(tmp_path, experiment.root, "backup", new_bundle, "--quiescent")
        assert reader.execute("SELECT count(*) FROM runs").fetchone() == (0,)
    assert old["project_id"] == new["project_id"] == experiment.store.project_id
    assert old["backup_point"] != new["backup_point"]
    assert old["history_head"]["revision"] < new["history_head"]["revision"]
    assert new["history_head"] == experiment.store.tracking_project_head()
    assert new["store_format"] == {"application_id": 0x414D4C31, "user_version": 3}
    assert [item["id"] for item in new["runs"]] == [run]
    assert {item["id"] for item in new["artifacts"]} == {item["id"] for item in saved_history["artifacts"]}
    assert "history.sqlite3-wal" not in new["files"]
    with closing(sqlite3.connect(new_bundle / "store/history.sqlite3")) as db:
        assert db.execute("SELECT id FROM runs").fetchall() == [(run,)]

    expected = tmp_path / "independent-inventory.json"
    shutil.copyfile(new_bundle / "backup.json", expected)
    with pytest.raises(ExperimentError) as self_check:
        Experiment.check_backup(new_bundle, expected=new_bundle / "backup.json")
    assert self_check.value.code == "invalid_request"
    unsupported_target = store_area / "uncreated" / "store"
    failure = cli(tmp_path, unsupported_target, "restore", old_bundle, "--expected-manifest", expected, exit_code=1)
    assert failure["code"] == "backup_point_mismatch"
    assert failure["details"] == {"expected": new["backup_point"], "actual": old["backup_point"]}
    assert not unsupported_target.parent.exists()
    unchecked = Experiment.check_backup(old_bundle)
    assert unchecked["reader_supported"] and not unchecked["expected_point_confirmed"]
    assert unchecked["internal_consistency"] == "verified"
    assert Experiment.restore_backup(old_bundle, store_area / "intentional-old", expected=old["backup_point"])[
        "expected_point_confirmed"]

    experiment.root.rename(store_area / "retired-original")
    shutil.rmtree(PROJECT / "data/mock/work" / store_area.name / "original", ignore_errors=True)
    restored = store_area / "restored"
    restored.mkdir()
    installed = cli(tmp_path, restored, "restore", new_bundle, "--expected-manifest", expected)
    assert installed["manifest"] == new and installed["expected_point_confirmed"]
    with zipfile.ZipFile(new_bundle / "reader.zip") as reader:
        reader.extractall(tmp_path / "reader")
    assert cli(tmp_path, restored, "history", "--run", run, reader=tmp_path / "reader/src") == saved_history
    assert Experiment(restored, source=PROJECT, read_only=True).verify()["ready"]

    # An internally valid old SQLite main file must not pass as the newer point.
    shutil.copyfile(old_bundle / "store/history.sqlite3", new_bundle / "store/history.sqlite3")
    with pytest.raises(ExperimentError) as damaged:
        Experiment.check_backup(new_bundle, expected=expected)
    assert damaged.value.code == "invalid_backup"
    assert damaged.value.details["changed"] == ["history.sqlite3"]


def test_backup_reader_format_mismatch_is_distinct_from_damaged_bundle(store_area):
    original = Experiment(store_area / "original", source=PROJECT)
    original.branch()
    bundle = store_area / "bundle"
    manifest = original.backup(bundle, quiescent=True)
    history = bundle / "store/history.sqlite3"
    with closing(sqlite3.connect(history)) as db:
        db.execute("PRAGMA user_version=2")
    # Simulate a valid receipt from an older compatible Reader. No version-2
    # reader is required to inspect the external format and expected point.
    content = history.read_bytes()
    manifest["store_format"]["user_version"] = 2
    manifest["files"]["history.sqlite3"] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    (bundle / "backup.json").write_text(json.dumps(manifest))
    checked = Experiment.check_backup(bundle, expected=manifest["backup_point"])
    assert not checked["reader_supported"] and checked["expected_point_confirmed"]
    target = store_area / "restore" / "store"
    with pytest.raises(ExperimentError) as unsupported:
        Experiment.restore_backup(bundle, target, expected=manifest["backup_point"])
    assert unsupported.value.code == "unsupported_store"
    assert unsupported.value.details["store_format"]["user_version"] == 2
    assert not target.parent.exists()


def test_unknown_writer_remains_occupied_until_fenced_release_and_exact_resume(tmp_path, store_area, monkeypatch):
    experiment = Experiment(store_area / "original", source=PROJECT)
    branch = experiment.branch()
    producer = finished_training(experiment, branch)
    with experiment.store.transaction() as db:
        points = [item for item in experiment.store.artifacts.list(db, producer) if item["kind"] == "checkpoint"]
    ordered = sorted(points, key=lambda item: item["order"])
    chosen, latest = ordered[0], ordered[-1]
    assert chosen["id"] != latest["id"]

    def lost_launch(run, plan):
        with experiment.store.transaction(write=True) as db:
            experiment.store.update_run(db, run, status="running", execution_host="lost-worker.invalid",
                                        worker_process={"pid": 23, "start": 17, "namespace": "lost"})
            experiment.store.artifacts.acquire(db, latest["id"], run + ":possible-reader")

    with monkeypatch.context() as remote:
        remote.setattr(experiment, "_launch", lost_launch)
        run = experiment.start(branch, evaluate=latest["id"])

    status = experiment.wait(run, timeout=0)
    assert status["status"] == "running" and status["state_confirmed"] is False
    with pytest.raises(ExperimentError, match="quiescent") as busy:
        experiment.backup(store_area / "must-not-publish", quiescent=True)
    assert busy.value.details["active_runs"] == [run]

    reason = "Execution host and exit evidence were lost"
    options = {"checkpoint": chosen["id"], "reason": reason, "request_id": "release-once"}

    def verify(challenge):
        scope = challenge["scope"]
        assert scope["recovery_source"]["checkpoint_id"] == chosen["id"]
        assert scope["writer"]["execution_host"] == "lost-worker.invalid"
        assert set(scope["canonical_targets"]) == {"store", "datasets", "dataset_catalogs"}
        return {"challenge": challenge, "write_access_revoked": True, "permanent": True,
                "authority": "mock storage controller", "reference": "installed-fence-17"}

    def wrong_scope(challenge):
        result = verify(challenge)
        result["challenge"]["scope"]["canonical_targets"].pop("datasets")
        return result

    with pytest.raises(ExperimentError) as unverified:
        experiment.recover(run, verify_isolation=wrong_scope, **options)
    assert unverified.value.code == "isolation_unverified"
    with pytest.raises(ExperimentError) as retry_busy:
        experiment.start(branch, CONFIG)
    assert retry_busy.value.code == "branch_busy"

    def racing_advance(challenge):
        result = verify(challenge)
        with experiment.store.transaction(write=True) as db:
            experiment.store.event(db, producer, "operator_note", {"kind": "test concurrent history change"})
        return result

    with pytest.raises(ExperimentError) as outdated:
        experiment.recover(run, verify_isolation=racing_advance, **options)
    assert outdated.value.code == "recovery_source_changed"
    old_head = experiment.store.tracking_project_head()
    with experiment.store.transaction() as db:
        path = experiment.store.artifacts.path(db, chosen["id"], "states")
    state = path.read_bytes()
    path.write_bytes(b"damaged checkpoint")
    with pytest.raises(ExperimentError) as damaged:
        experiment.recover(run, verify_isolation=verify, **options)
    assert damaged.value.code == "recovery_source_unverified"
    path.write_bytes(state)

    def reject_component_restore(record, point):
        raise ExperimentError("invalid_config", "Test Trainer rejected the continuation state")

    with monkeypatch.context() as incompatible:
        incompatible.setattr(experiment, "_verify_resume_checkpoint", reject_component_restore)
        with pytest.raises(ExperimentError) as rejected:
            experiment.recover(run, verify_isolation=verify, **options)
        assert rejected.value.code == "recovery_source_unverified"
    assert experiment.status(run)["status"] == "running"

    verifier = tmp_path / "verify-fence"
    verifier.write_text(f"#!{sys.executable}\n" + '''import json
import sys

challenge = json.load(sys.stdin)
assert challenge["scope"]["writer"]["execution_host"] == "lost-worker.invalid"
assert sorted(challenge["scope"]["canonical_targets"]) == ["dataset_catalogs", "datasets", "store"]
json.dump({"challenge": challenge, "write_access_revoked": True, "permanent": True,
           "authority": "mock storage controller", "reference": "installed-fence-17"}, sys.stdout)
''')
    verifier.chmod(0o700)
    result = cli(PROJECT, experiment.root, "recover", run, "--checkpoint", options["checkpoint"],
                 "--reason", reason, "--request-id", options["request_id"], "--isolation-verifier", verifier)
    assert result["operation"] == "release_branch" and result["reason"] == reason
    assert result["checkpoint_run_id"] == producer and result["checkpoint_id"] == chosen["id"]
    assert result["recovery_source"]["history_head"] == old_head
    assert result["recovery_source"]["checkpoint_sha256"] == hashlib.sha256(state).hexdigest()
    assert experiment.recover(run, verify_isolation=None, **options) == result
    with pytest.raises(ExperimentError) as conflict:
        experiment.recover(run, verify_isolation=None, **{**options, "reason": "Different reason"})
    assert conflict.value.code == "invalid_request"

    fresh = Experiment(experiment.root, source=PROJECT, existing=True)
    history = fresh.history(run)
    assert [event["payload"] for event in history["events"] if event["kind"] == "disaster_recovery"] == [result]
    assert all(event["kind"] != "run_finished" for event in history["events"])
    status = fresh.status(run, reconcile=True)
    assert status["status"] == "interrupted" and status["termination"] == "admin_cut_off"
    assert status["termination_confirmed"] is False and status["ended_at"] is None
    assert status["admin_recovery"] == result
    with fresh.store.transaction() as db:
        assert fresh.store.active_run(db, branch) is None
        assert db.execute("SELECT 1 FROM checkpoint_users WHERE checkpoint_id=? AND user=?",
                          (latest["id"], run + ":possible-reader")).fetchone()
    assert fresh.verify()["ready"]
    candidate = fresh.status(producer)
    assert candidate["resume_availability"]["checkpoint_id"] == chosen["id"]
    verified = fresh.status(producer, verify_resume=True)
    assert verified["resume_availability"]["state"] == "restore_verified"
    assert verified["resume_checkpoint_available"] == chosen["id"]
    resumed_run = fresh.resume(branch)
    resumed = fresh.wait(resumed_run, timeout=60)
    assert resumed["status"] == "succeeded", (resumed["stage_reasons"], resumed["error"])
    assert resumed["initial_checkpoint"] == chosen["id"] and resumed["resume_from"] == producer
    with fresh.store.transaction(write=True) as db:
        db.execute("DELETE FROM events WHERE run_id=? AND kind='disaster_recovery'", (run,))
    assert any(issue.get("item") == "disaster_recovery" and issue["run_id"] == run
               for issue in fresh.verify()["issues"])
