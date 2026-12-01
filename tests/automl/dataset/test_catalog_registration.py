import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from automl.dataset import catalog
from examples.xor.components.data import InlineDataset


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    store = tmp_path / "data/mock/store"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    data = InlineDataset.build({"splits": {"hidden": [[1, 0, 1]]}}, root=tmp_path)
    data.create_version("fixed")
    return data, store


def _execute(path, sql, *args):
    with closing(sqlite3.connect(path)) as db, db:
        return db.execute(sql, args).fetchall()


def _verify_catalog(store, path):
    before = path.read_bytes()
    count, issues = catalog.verify_catalogs(store, ())
    assert count == 1
    assert path.read_bytes() == before
    return issues


def test_generated_reads_diagnose_changed_registration_receipt(dataset):
    data, store = dataset
    sample = data.register_generated("derived", content=[17])
    assert data.get_generated(sample) == {"recipe": None, "content": [17]}
    assert data.verify_generated(sample, [17]) is True
    assert data.verify_generated(sample, [18]) is False

    # Change only the row; its original receipt still commits to [17].
    _execute(data.catalog, "UPDATE generated SET registration=? WHERE request='derived'",
             b'{"content": [18], "recipe": null}\n')
    for read in (
        lambda: data.get_generated(sample),
        lambda: data.verify_generated(sample, [17]),
        lambda: data.verify_generated(sample, [18]),
        lambda: data.registration_status("derived"),
        lambda: data.register_generated("derived", content=[17]),
        lambda: data.ensure_recipe(sample),
    ):
        with pytest.raises(ValueError, match="Inconsistent generated registration 'derived'.*receipt"):
            read()
    [issue] = _verify_catalog(store, data.catalog)
    assert "Inconsistent generated registration 'derived'" in issue["reason"]


def test_generated_receipt_is_read_from_the_registration_snapshot(dataset, monkeypatch):
    data, _ = dataset
    sample = data.register_generated("derived", content=[17])
    receipt = catalog._receipt

    def remove_after_row(db, kind, key):
        if (kind, key) == ("generated", "derived"):
            _execute(data.catalog, "DELETE FROM catalog_receipts WHERE kind='generated' AND key='derived'")
        return receipt(db, kind, key)

    assert _execute(data.catalog, "PRAGMA journal_mode=WAL") == [("wal",)]
    with monkeypatch.context() as patch:
        patch.setattr(catalog, "_receipt", remove_after_row)
        assert data.get_generated(sample) == {"recipe": None, "content": [17]}
    with pytest.raises(ValueError, match="Inconsistent generated registration 'derived'.*receipt"):
        data.get_generated(sample)


def test_generated_reads_leave_a_missing_catalog_missing(dataset):
    data, _ = dataset
    sample = data.register_generated("derived", content=[17])
    data.catalog.unlink()
    for read in (lambda: data.get_generated(sample), lambda: data.registration_status("derived"),
                 lambda: data.ensure_recipe(sample)):
        with pytest.raises(ValueError, match="Missing registered dataset catalog"):
            read()
        assert not data.catalog.exists()


@pytest.mark.parametrize(("changes", "diagnostic"), [
    (["DELETE FROM catalog_receipts WHERE kind='request' AND key='fixed'"], "creation receipt: fixed"),
    (["DELETE FROM requests WHERE id='fixed'"], "creation receipt: fixed"),
    (["UPDATE catalog_receipts SET digest='wrong' WHERE kind='request' AND key='fixed'"],
     "creation receipt: fixed"),
    (["DELETE FROM versions"], "Incomplete dataset version registration"),
    (["DELETE FROM requests", "DELETE FROM catalog_receipts WHERE kind='request'"],
     "without matching creation requests"),
    (["DELETE FROM catalog_receipts WHERE kind='generated' AND key='derived'"],
     "Missing or changed registration receipt"),
    (["DELETE FROM generated WHERE request='derived'"], "Receipt has no request"),
    (["UPDATE generated SET id=NULL, registration=NULL, recipe=NULL WHERE request='derived'"],
     "Unsuccessful attempt has published content or a receipt"),
    (["DELETE FROM generated_attempts WHERE request='derived'"], "Current attempt disagrees"),
])
def test_catalog_verify_checks_request_receipt_version_and_attempt_relations(dataset, changes, diagnostic):
    data, store = dataset
    data.register_generated("derived", content=[17])
    assert _verify_catalog(store, data.catalog) == []
    for change in changes:
        _execute(data.catalog, change)
    [issue] = _verify_catalog(store, data.catalog)
    assert diagnostic in issue["reason"]


def test_retry_is_pending_and_older_attempt_cannot_overwrite_later_failure(dataset, monkeypatch):
    data, store = dataset
    with pytest.raises(ValueError, match="needs a recipe or content") as first:
        data.register_generated("derived")
    first_reason = str(first.value)
    assert data.registration_status("derived") == {"status": "failed", "reason": first_reason}

    checking, release = Event(), Event()
    recipe = {"expected_sha256": hashlib.sha256(b"[17]\n").hexdigest()}
    check_recipe = data._check_recipe

    def check(recipe, content):
        checking.set()
        assert release.wait(10)
        check_recipe(recipe, content)

    reader = InlineDataset.build({"splits": {"hidden": [[1, 0, 1]]}}, root=data.root)
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(data, "_check_recipe", check)
        stale = pool.submit(data.register_generated, "derived", recipe=recipe, content=[17])
        try:
            assert checking.wait(10)
            assert reader.registration_status("derived") == {"status": "pending"}
            assert _verify_catalog(store, data.catalog) == []
            with pytest.raises(ValueError, match="no comparison reference") as latest:
                reader.register_generated("derived", recipe={})
            latest_reason = str(latest.value)
        finally:
            release.set()
        with pytest.raises(ValueError, match="attempt 2 was superseded"):
            stale.result(timeout=10)

    assert reader.registration_status("derived") == {"status": "failed", "reason": latest_reason}
    sample = reader.register_generated("derived", recipe=recipe, content=[17])
    assert reader.registration_status("derived") == {"status": "succeeded", "sample_id": sample}
    assert data.register_generated("derived", recipe=recipe, content=[17]) == sample
    with pytest.raises(ValueError, match="different content"):
        data.register_generated("derived", content=[18])
    assert _execute(data.catalog, "SELECT number,status,reason FROM generated_attempts ORDER BY number") == [
        (1, "failed", first_reason), (2, "superseded", None), (3, "failed", latest_reason),
        (4, "succeeded", None),
    ]
    assert _execute(data.catalog, "SELECT count(*) FROM generated") == [(1,)]
    assert _verify_catalog(store, data.catalog) == []


def test_concurrent_identical_registration_returns_one_success(dataset, monkeypatch):
    data, _ = dataset
    checking, release = Event(), Event()
    recipe = {"expected_sha256": hashlib.sha256(b"[17]\n").hexdigest()}
    check_recipe = data._check_recipe

    def check(recipe, content):
        checking.set()
        assert release.wait(10)
        check_recipe(recipe, content)

    reader = InlineDataset.build({"splits": {"hidden": [[1, 0, 1]]}}, root=data.root)
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(data, "_check_recipe", check)
        older = pool.submit(data.register_generated, "derived", recipe=recipe, content=[17])
        try:
            assert checking.wait(10)
            winner = reader.register_generated("derived", recipe=recipe, content=[17])
        finally:
            release.set()
        assert older.result(timeout=10) == winner
    assert _execute(data.catalog, "SELECT id FROM generated") == [(winner,)]
    assert _execute(data.catalog, "SELECT number,status FROM generated_attempts ORDER BY number") == [
        (1, "succeeded"),
    ]


def test_legacy_catalog_is_read_directly_and_write_preserves_its_failure(dataset):
    data, store = dataset
    sample = data.register_generated("saved", content=[17])
    with pytest.raises(ValueError) as error:
        data.register_generated("retry")
    with closing(sqlite3.connect(data.catalog)) as db, db:
        db.executescript("BEGIN; DROP TABLE generated_attempts; PRAGMA user_version=0; COMMIT;")

    before = data.catalog.read_bytes()
    assert data.get_generated(sample) == {"recipe": None, "content": [17]}
    assert data.register_generated("saved", content=[17]) == sample
    assert data.registration_status("retry") == {"status": "failed", "reason": str(error.value)}
    assert _verify_catalog(store, data.catalog) == []
    assert data.catalog.read_bytes() == before

    retry = data.register_generated("retry", content=[18])
    assert data.get_generated(retry) == {"recipe": None, "content": [18]}
    assert _execute(data.catalog, "PRAGMA user_version") == [(1,)]
    assert _execute(data.catalog, "SELECT request,number,status,reason FROM generated_attempts ORDER BY request,number") == [
        ("retry", 1, "failed", str(error.value)), ("retry", 2, "succeeded", None),
        ("saved", 1, "succeeded", None),
    ]
    assert _verify_catalog(store, data.catalog) == []
