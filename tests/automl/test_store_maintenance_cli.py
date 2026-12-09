"""Cold backup and conversion through the installed CLI entry point."""

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from automl import cli
from automl.experiment.manager import shutdown
from automl.paths import store_work_directory


@pytest.fixture
def stores():
    root = Path(__file__).resolve().parents[2] / "data/mock/store"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix="maintenance-cli-") as directory:
        parent = Path(directory)
        try:
            yield parent
        finally:
            for name in ("converted", "restored"):
                store = parent / name
                shutdown(store)
                shutil.rmtree(store_work_directory(store), ignore_errors=True)


def test_convert_quiesce_and_read_cold_copy(stores, capsys):
    source, destination = stores / "source", stores / "converted"
    source.mkdir()
    (source / "blobs").mkdir()
    schema = Path(cli.__file__).parent / "experiment/schema.sql"
    with closing(sqlite3.connect(source / "store.sqlite")) as db, db:
        db.executescript(schema.read_text(encoding="utf-8"))
        db.execute("INSERT INTO project VALUES (1, 'portable-project')")
    assert cli.main(["migrate-sqlite", "--source", str(source), "--destination", str(destination)]) == 0
    assert json.loads(capsys.readouterr().out)
    assert cli.main(["judge", "--store", str(destination), "--request-id", "j", "--body", "hello"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert cli.main(["quiesce", "--store", str(destination)]) == 0
    assert json.loads(capsys.readouterr().out)["quiesced"]
    assert not (destination / "store.duckdb.wal").exists()

    restored = stores / "restored"
    shutil.copytree(destination, restored)
    assert cli.main(["--store", str(restored), "judge", "--request-id", "j", "--body", "hello"]) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert cli.main(["--store", str(restored), "quiesce"]) == 0


def test_maintenance_rejects_request_options(tmp_path, capsys):
    assert cli.main(["--request-id", "unused", "quiesce", "--store", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "invalid_request"
