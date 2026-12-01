"""Catalog format readers survive transfer independently of every run and checkout."""

import hashlib
import importlib.util
import json
import shutil
import sqlite3
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from automl.experiment import Experiment, ExperimentError


STRICT = """import json
def read(db):
    versions = {}
    for version, payload in db.execute('SELECT id,splits FROM versions'):
        if set(json.loads(payload)) != {'held_out'}:
            raise ValueError('Unsupported catalog split')
        versions[version] = None
    return versions
"""
PERMISSIVE = "def read(db): return dict.fromkeys(v for v, in db.execute('SELECT id FROM versions'))\n"
DELEGATED = "    from pkgutil import resolve_name\n    return resolve_name('audit_helper.read')(db)\n"


def _load_module(project, name, code, monkeypatch):
    path = project / (name + ".py")
    path.write_text(code)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _dataset_class(project, audit_body, monkeypatch):
    project.mkdir(parents=True)
    monkeypatch.syspath_prepend(str(project))
    monkeypatch.setenv("PYTHONPATH", str(project))
    module = _load_module(project, "audit_project", (
        "from examples.xor.components.data import InlineDataset\n"
        "class LocalDataset(InlineDataset):\n"
        "    catalog_reader = 'audit_project.audit'\n"
        "def audit(store, db):\n" + audit_body
    ), monkeypatch)
    return module.LocalDataset


def _dataset(cls, project, split="held_out", label=0):
    return cls.build({"splits": {split: [[1, 0, label]]}}, root=project)


def _store_hashes(store):
    return {p.relative_to(store): hashlib.sha256(p.read_bytes()).digest()
            for p in store.rglob("*") if p.is_file()}


def _verify(store, project):
    before = _store_hashes(store)
    report = Experiment(store, source=project, read_only=True).verify()
    assert _store_hashes(store) == before
    return report


def _assert_versions(catalog, requests):
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as db:
        assert dict(db.execute("SELECT id,version FROM requests")) == requests
        assert {v for (v,) in db.execute("SELECT id FROM versions")} == set(requests.values())
        assert dict(db.execute("SELECT key,digest FROM catalog_receipts WHERE kind='request'")) == requests
        versions = dict(db.execute("SELECT key,digest FROM catalog_receipts WHERE kind='version'"))
        assert versions == dict.fromkeys(requests.values())


@pytest.mark.parametrize("audit_body", [
    "    import audit_helper\n    return audit_helper.read(db)\n",
    "    import importlib.util\n    return importlib.import_module('audit_helper').read(db)\n",
    DELEGATED,
], ids=["import", "importlib", "pkgutil"])
def test_unused_custom_catalog_keeps_its_reader_after_transfer(tmp_path, monkeypatch, audit_body):
    project = tmp_path / "original" / "source"
    cls = _dataset_class(project, audit_body, monkeypatch)
    _load_module(project, "audit_helper", STRICT, monkeypatch)
    original = tmp_path / "original" / "data" / "store"
    monkeypatch.setenv("AUTOML_STORE", str(original))
    Experiment(original, source=project).branch()

    dataset = _dataset(cls, project)
    first = dataset.create_version("first")
    receipt_path, = (original / "dataset_catalogs").glob("*.json")
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    archive = original / "sources" / (receipt["source_id"] + ".zip")
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.read("audit_helper.py").decode() == STRICT
    initial = _store_hashes(original)
    assert _verify(original, project)["ready"]
    failing = "def read(db): raise ValueError('live helper failed')\n"
    _load_module(project, "audit_helper", failing, monkeypatch)
    assert _verify(original, project)["ready"]
    _load_module(project, "audit_helper", PERMISSIVE, monkeypatch)
    assert _verify(original, project)["ready"]
    with pytest.raises(ValueError, match="Unsupported catalog split"):
        _dataset(cls, project, "unexpected", 1).create_version("retry")
    _assert_versions(dataset.catalog, {"first": first})
    assert _store_hashes(original) == initial
    assert dataset.open_version(first).get_sample("held_out/0").metadata["label"] == 0
    _load_module(project, "audit_helper", STRICT, monkeypatch)
    assert _verify(original, project)["ready"]
    _load_module(project, "audit_helper", failing, monkeypatch)
    second = _dataset(cls, project, label=1).create_version("retry")
    assert second != first and dataset.create_version("retry") == second
    assert dataset.open_version(second).get_sample("held_out/0").metadata["label"] == 1
    _assert_versions(dataset.catalog, {"first": first, "retry": second})
    assert _verify(original, project)["ready"]
    assert receipt_path.read_bytes() == receipt_bytes
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt["source_id"]

    restored = tmp_path / "restored" / "data" / "store"
    shutil.copytree(original, restored)
    original.parent.parent.rename(tmp_path / "offline")
    assert not original.exists() and not project.exists()
    monkeypatch.delenv("AUTOML_STORE")
    monkeypatch.delitem(sys.modules, "audit_helper")
    monkeypatch.delitem(sys.modules, "audit_project")
    moved = Experiment(restored, source=tmp_path / "empty_project", read_only=True)
    assert moved.tracking_revisions() == {}
    assert not (restored.parent / "work").exists()
    report = _verify(restored, moved.source)
    assert report["ready"] and report["issues"] == []
    assert (restored / "dataset_catalogs" / receipt_path.name).read_bytes() == receipt_bytes
    copied_archive = restored / "sources" / archive.name
    assert hashlib.sha256(copied_archive.read_bytes()).hexdigest() == receipt["source_id"]
    _assert_versions(restored / receipt["path"], {"first": first, "retry": second})
    copied_archive.unlink()
    report = _verify(restored, moved.source)
    assert not report["ready"] and any(receipt["source_id"] in issue["reason"] for issue in report["issues"])
    monkeypatch.setenv("AUTOML_STORE", str(restored))
    restored_dataset = _dataset(cls, project)
    with pytest.raises(ExperimentError, match="Cannot restore project source"):
        restored_dataset.create_version("missing-auditor")
    with pytest.raises(ExperimentError, match="Cannot restore project source"):
        restored_dataset.register_generated("sample", content=[1])
    assert restored_dataset.registration_status("sample")["status"] == "failed"
    _assert_versions(restored_dataset.catalog, {"first": first, "retry": second})


def test_catalog_rejects_helper_available_only_in_caller(tmp_path, monkeypatch):
    project, store = tmp_path / "project", tmp_path / "store"
    cls = _dataset_class(project, DELEGATED, monkeypatch)
    caller = tmp_path / "caller"
    caller.mkdir()
    _load_module(caller, "audit_helper", PERMISSIVE, monkeypatch)
    monkeypatch.syspath_prepend(str(caller))
    monkeypatch.setenv("PYTHONPATH", str(caller))
    monkeypatch.setenv("AUTOML_STORE", str(store))
    Experiment(store, source=project).branch()
    dataset = _dataset(cls, project)
    with pytest.raises(ValueError, match="No module named 'audit_helper'"):
        dataset.create_version("missing-helper")
    receipt = json.loads(next((store / "dataset_catalogs").glob("*.json")).read_bytes())
    with zipfile.ZipFile(store / "sources" / (receipt["source_id"] + ".zip")) as bundle:
        assert "audit_helper.py" not in bundle.namelist()
    report = _verify(store, project)
    assert not report["ready"]
    assert any("No module named 'audit_helper'" in i["reason"] for i in report["issues"])
    with closing(sqlite3.connect(dataset.catalog)) as db:
        assert db.execute("SELECT kind FROM catalog_receipts").fetchall() == [("format",)]
        assert db.execute("SELECT * FROM requests").fetchall() == []


@pytest.mark.parametrize(("content", "reason"), [
    ([0], "Unsupported generated content"),
    ([], "version receipts disagree"),
])
def test_generated_candidate_is_audited_before_success_and_can_retry(tmp_path, monkeypatch, content, reason):
    project, store = tmp_path / "project", tmp_path / "store"
    cls = _dataset_class(project, DELEGATED, monkeypatch)
    helper = """import json
def read(db):
    for request, payload in db.execute("SELECT request,registration FROM generated WHERE id IS NOT NULL"):
        if not db.execute("SELECT 1 FROM catalog_receipts WHERE kind='generated' AND key=?", (request,)).fetchone():
            raise ValueError('Missing generated receipt')
        content = json.loads(payload)['content']
        if content == []:
            return {}
        if content != [1]:
            raise ValueError('Unsupported generated content')
    return dict.fromkeys(v for v, in db.execute('SELECT id FROM versions'))
"""
    _load_module(project, "audit_helper", helper, monkeypatch)
    monkeypatch.setenv("AUTOML_STORE", str(store))
    Experiment(store, source=project).branch()
    dataset = _dataset(cls, project)
    first = dataset.create_version("first")
    _load_module(project, "audit_helper", PERMISSIVE, monkeypatch)
    with pytest.raises(ValueError, match=reason) as failure:
        dataset.register_generated("sample", content=content)
    assert dataset.registration_status("sample") == {"status": "failed", "reason": str(failure.value)}
    with closing(sqlite3.connect(dataset.catalog)) as db:
        assert db.execute("SELECT id,registration,recipe FROM generated").fetchall() == [(None, None, None)]
        assert not db.execute("SELECT 1 FROM catalog_receipts WHERE kind='generated'").fetchone()
    _assert_versions(dataset.catalog, {"first": first})
    assert _verify(store, project)["ready"]
    sample = dataset.register_generated("sample", content=[1])
    assert dataset.register_generated("sample", content=[1]) == sample
    assert dataset.get_generated(sample) == {"recipe": None, "content": [1]}
    assert _verify(store, project)["ready"]


def test_binding_requires_reader_module_in_saved_project(tmp_path, monkeypatch):
    project, store = tmp_path / "project", tmp_path / "store"
    cls = _dataset_class(project, DELEGATED, monkeypatch)
    cls.catalog_reader = "json.loads"
    monkeypatch.setenv("AUTOML_STORE", str(store))
    dataset = _dataset(cls, project)
    with pytest.raises(ValueError, match="'json' is absent from the saved project source"):
        dataset.create_version("not-a-saved-reader")
    assert not dataset.catalog.exists()
    assert not list((store / "dataset_catalogs").glob("*.json"))


def test_two_catalog_sources_keep_separate_helpers(tmp_path, monkeypatch):
    project, store = tmp_path / "project", tmp_path / "store"
    cls = _dataset_class(project, DELEGATED, monkeypatch)
    monkeypatch.setenv("AUTOML_STORE", str(store))
    Experiment(store, source=project).branch()
    datasets = []
    for split in ("held_out", "other"):
        _load_module(project, "audit_helper", STRICT.replace("held_out", split), monkeypatch)
        data = _dataset(cls, project, split)
        data.catalog = data.catalog.with_name(split + ".sqlite3")
        data.create_version("first")
        datasets.append(data)
    receipts = [json.loads(p.read_bytes()) for p in (store / "dataset_catalogs").glob("*.json")]
    assert {r["reader"] for r in receipts} == {"audit_project.audit"}
    assert len({r["source_id"] for r in receipts}) == 2
    for data, rejected in zip(datasets, ("other", "held_out")):
        wrong = _dataset(cls, project, rejected)
        wrong.catalog = data.catalog
        with pytest.raises(ValueError, match="Unsupported catalog split"):
            wrong.create_version("wrong")
    assert _verify(store, project)["ready"]


def test_concurrent_candidates_audit_the_locked_wal_state(tmp_path, monkeypatch):
    project, store = tmp_path / "project", tmp_path / "store"
    cls = _dataset_class(project, """
    import sqlite3
    versions = dict.fromkeys(v for v, in db.execute("SELECT id FROM versions"))
    assert set(versions) == {v for v, in db.execute("SELECT version FROM requests")}
    assert set(versions) == {v for v, in db.execute("SELECT key FROM catalog_receipts WHERE kind='version'")}
    try:
        db.execute("DELETE FROM requests")
    except sqlite3.OperationalError as exc:
        assert "readonly" in str(exc)
    else:
        raise ValueError("Writable audit connection")
    if len(versions) > 2:
        raise ValueError("Catalog allows only two versions")
    return versions
""", monkeypatch)
    monkeypatch.setenv("AUTOML_STORE", str(store))
    Experiment(store, source=project).branch()
    dataset = _dataset(cls, project)
    first = dataset.create_version("first")
    start = Barrier(2)

    def register(split):
        candidate = _dataset(cls, project, split)
        start.wait(timeout=10)
        try:
            return split, candidate.create_version(split)
        except ValueError as exc:
            assert "Catalog allows only two versions" in str(exc)
            return split, None

    with closing(sqlite3.connect(dataset.catalog)) as wal, ThreadPoolExecutor(2) as pool:
        assert wal.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        results = dict(pool.map(register, ("one", "two")))
        accepted = {key: value for key, value in results.items() if value is not None}
        assert len(accepted) == 1
        _assert_versions(dataset.catalog, {"first": first, **accepted})
        assert Experiment(store, source=project, read_only=True).verify()["ready"]


def test_run_audits_the_catalog_each_component_opened(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "comparison.py").write_text("""
from automl.evaluator import Evaluator
from examples.xor.components.data import InlineDataset

class LocalDataset(InlineDataset):
    @classmethod
    def build(cls, settings, *, root):
        instance = super().build(settings, root=root)
        split, = settings["splits"]
        instance.catalog = instance.catalog.with_name(split + ".sqlite3")
        return instance

    @classmethod
    def verify_version(cls, settings, root, version_id):
        cls.build(settings, root=root).open_version(version_id)

class Compare(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        for name in ("day", "night"):
            version, data = context.open_dataset(components, name)
            sample, = data.iter_samples(split=name)
            context.record_result(name, {"version": version, "id": sample.sample_id},
                                  int(predictions) == sample.metadata["label"])
        return {"complete": True}
""")
    specs = {
        name: {"implementation": "comparison.LocalDataset",
               "settings": {"splits": {name: [[0, 0, label]]}}}
        for name, label in (("day", 0), ("night", 1))
    }
    specs["evaluator"] = {"implementation": "comparison.Compare"}
    (project / "compare.yaml").write_text(json.dumps({"plan": ["evaluate"], "components": specs}))
    (project / "prediction.txt").write_text("1")
    experiment = Experiment(tmp_path / "store", source=project)
    run = experiment.start(experiment.branch(), "compare.yaml", predictions="prediction.txt")
    result = experiment.wait(run, timeout=60)
    assert result["status"] == "succeeded", result["error"]
    assert len(set(result["dataset_versions"].values())) == 2
    assert experiment.verify()["issues"] == []

    # Lose the database and its entire inventory entry, as can happen in an
    # incomplete backup. The real run still names the catalog that it used.
    inventory = experiment.root / "dataset_catalogs"
    for entry in inventory.glob("*.json"):
        path = experiment.root / json.loads(entry.read_bytes())["path"]
        if path.name == "day.sqlite3":
            path.unlink()
            entry.unlink()
            break
    else:
        pytest.fail("Missing fixture catalog")
    report = experiment.verify()
    assert not report["ready"]
    assert any("day.sqlite3" in str(issue) for issue in report["issues"])
