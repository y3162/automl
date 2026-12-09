import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl.experiment import Error, Store
from automl.experiment import manager
from automl.experiment.database import Database
from automl.paths import store_work_directory


@pytest.fixture
def stores():
    parent = Path(__file__).resolve().parents[3] / "data/mock/store"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix="store-manager-") as directory:
        roots = [Path(directory) / name for name in ("first", "second")]
        try:
            for root in roots:
                Store(root).judge(request_id="seed", body="initial judgment")
            yield roots
        finally:
            for root in roots:
                manager.shutdown(root)
                shutil.rmtree(store_work_directory(root), ignore_errors=True)


@pytest.mark.parametrize("write", [False, True])
def test_locks_remain_held_by_callers_across_owner_loss(stores, write):
    root, other = stores
    db = Database(root)
    with closing(manager.connect(root, db.path, write=write)) as old:
        assert old.execute("SELECT count(*) FROM judgments").fetchone()[0] == 1
        os.kill(old.manager_pid, signal.SIGKILL)
        with pytest.raises(manager.UnavailableError):
            old.execute("SELECT 1")

        # A writer may still be publishing a file. A reader may still be
        # using bytes selected by its original snapshot.
        with pytest.raises(Error) as blocked:
            with db.transaction(write=True, lock_timeout=0, exclusive_blobs=not write):
                pytest.fail("The replacement owner bypassed a live caller's file guard.")
        assert isinstance(blocked.value.__cause__, manager.BusyError)
        assert Store(other).judge(request_id="separate", body="independent writer").payload == {"judgment_id": 2}
    with db.transaction() as restarted:
        assert restarted.manager_pid != old.manager_pid
        assert restarted.execute("SELECT count(*) FROM judgments").fetchone()[0] == 1


def test_writer_disconnect_rolls_back_in_the_same_owner(stores):
    root, _ = stores
    db = Database(root)
    with db.transaction() as snapshot:
        owner = snapshot.manager_pid

    result = subprocess.run(
        [sys.executable, "-c", """
import os
import sys
from automl.experiment.database import Database

with Database(sys.argv[1]).transaction(write=True) as db:
    db.execute("UPDATE judgments SET body = 'uncommitted'")
    os._exit(17)
""", str(root)], capture_output=True, timeout=10,
    )
    assert result.returncode == 17, result.stderr.decode()
    with db.transaction(write=True, settle_write=True) as snapshot:
        assert snapshot.manager_pid == owner
        assert snapshot.execute("SELECT body FROM judgments").fetchone()[0] == "initial judgment"


def test_wait_deadline_survives_a_stalled_owner(stores):
    root, _ = stores
    with Database(root).transaction() as snapshot:
        owner = snapshot.manager_pid
    os.kill(owner, signal.SIGSTOP)
    try:
        started = time.monotonic()
        result = Store(root, read_only=True).wait(run_id=1, timeout=0.1).payload
        assert time.monotonic() - started < 2
        assert result["state"] is None
        assert result["deadline_reached"] is True
    finally:
        os.kill(owner, signal.SIGCONT)
    assert Store(root, read_only=True).read(record="judgment", judgment_id=1).payload["body"] == "initial judgment"
