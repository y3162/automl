"""Exercise frozen sources, actual dependency environments and source collection."""

import hashlib
import importlib.metadata
import json
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml

from automl.experiment import Experiment, ExperimentError, engine, replay
from examples.xor.components.data import InlineDataset


@pytest.fixture
def project():
    mock = Path(__file__).resolve().parents[3] / "data/mock"
    (mock / "store").mkdir(parents=True, exist_ok=True)
    (mock / "work").mkdir(parents=True, exist_ok=True)
    with (TemporaryDirectory(dir=mock / "store", prefix="source-") as retained,
          TemporaryDirectory(dir=mock / "work", prefix="source-") as disposable):
        work = Path(disposable)
        root = Path(retained)
        workspace = work / "project"
        workspace.mkdir()
        repo = mock.parents[1]
        for package in ("automl", "examples"):
            shutil.copytree(repo / "src" / package, workspace / "src" / package,
                            ignore=shutil.ignore_patterns("__pycache__"))
        try:
            yield root, workspace
        finally:
            shutil.rmtree(mock / "work" / root.name, ignore_errors=True)


def _prediction_run(root, source, implementation="score.Score", *, start=True):
    config = {"plan": ["evaluate"], "components": {"evaluator": {"implementation": implementation}}}
    (source / "score.yaml").write_text(yaml.safe_dump(config))
    (source / "prediction").write_bytes(b"2")
    experiment = Experiment(root, source=source)
    if not start:
        return experiment
    return experiment, experiment.start(experiment.branch(), "score.yaml", predictions="prediction")


def test_running_consumer_keeps_its_generation_and_reports_damage(project):
    root, source = project
    (source / "late_helper.py").write_text("MULTIPLIER = 3\n")
    (source / "score.py").write_text("""
import time
from automl.evaluator import Evaluator

class Score(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        ready = components.root / "started"
        ready.write_text(__file__)
        until = time.monotonic() + 20
        while not (components.root / "finish").exists():
            if time.monotonic() > until:
                raise RuntimeError("Timed out waiting for test release")
            time.sleep(0.025)
        from late_helper import MULTIPLIER
        context.record_result("value", {"sample_id": "value"}, int(predictions) * MULTIPLIER + 1)
        return {"complete": True}
""")
    exp, run = _prediction_run(root, source)
    marker = source / "started"
    finished = source / "finish"
    try:
        deadline = time.monotonic() + 20
        while not marker.exists() or not marker.read_text():
            assert time.monotonic() < deadline, exp.status(run)
            time.sleep(0.025)
        source_id = exp.status(run)["source_id"]
        old = Path(marker.read_text()).parent
        assert old == replay.restore_source(root, source_id)
        damaged = old / "late_helper.py"
        assert damaged.stat().st_mode & 0o222 == 0
        # Simulate a damaged work file after this worker claimed its tree.
        damaged.chmod(0o644)
        damaged.write_text("MULTIPLIER = 9\n")
        new = replay.restore_source(root, source_id)
        assert new != old
        assert (new / "late_helper.py").read_text() == "MULTIPLIER = 3\n"
        assert damaged.read_text() == "MULTIPLIER = 9\n"
    finally:
        finished.touch()
    result = exp.wait(run, timeout=20)
    assert result["status"] == "failed", result
    assert result["worker_error"]["code"] == "source_inconsistency"
    assert any(issue["item"] == "source_execution" and issue["source_id"] == source_id
               for issue in exp.verify(run)["issues"])
    healthy = exp.start(exp.branch(), "score.yaml", predictions="prediction")
    status = exp.wait(healthy, timeout=20)
    assert status["status"] == "succeeded", status
    assert status["source_id"] == source_id
    eid, = (e["evaluation_id"] for e in exp.list_evaluations(healthy, limit=10)["evaluations"])
    assert exp.get_result(healthy, eid, "value")["value"] == 7


def _version(directory, version):
    for entry in directory.glob("audit_numerics-*.dist-info"):
        shutil.rmtree(entry)
    dist = directory / f"audit_numerics-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: audit-numerics\nVersion: {version}\n")


def test_dependency_versions_follow_worker_and_component_semantics(project, monkeypatch):
    root, source = project
    original_sites = site.getsitepackages()
    environment = source.parent / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
    worker_site, = map(Path, site.getsitepackages([str(environment)]))
    for directory in map(Path, original_sites):
        for dependency in directory.iterdir():
            target = worker_site / dependency.name
            if not target.exists():
                target.symlink_to(dependency, target_is_directory=dependency.is_dir())
    shadow = source.parent / "shadow"
    shadow.mkdir()
    _version(shadow, "99.0")
    _version(worker_site, "1.0")
    monkeypatch.syspath_prepend(str(shadow))
    monkeypatch.setattr(sys, "executable", str(environment / "bin/python"))
    assert importlib.metadata.version("audit-numerics") == "99.0"
    (source / "score.py").write_text("""
from importlib.metadata import version
from automl.evaluator import Evaluator

class Score(Evaluator):
    @classmethod
    def dependencies(cls, name, components, plan):
        return ("audit-numerics",)

    @classmethod
    def dependency_incompatibilities(cls, name, components, plan, recorded, current):
        if current["audit-numerics"] == "3.0":
            return {"audit-numerics": "Version 3 changes the score representation"}
        return {}

    def evaluate(self, components, context, model, *, predictions=None):
        context.record_result("version", {"sample_id": "version"}, version("audit-numerics"))
        return {"complete": True}
""")
    exp = _prediction_run(root, source, start=False)
    launch = engine.launch

    def replace_after_admission(store, run, **options):
        assert replay.read_manifest(root, run)["environment"]["audit-numerics"] == "1.0"
        _version(worker_site, "2.0")
        return launch(store, run, **options)

    monkeypatch.setattr(engine, "launch", replace_after_admission)
    run = exp.start(exp.branch(), "score.yaml", predictions="prediction")
    outcome = exp.wait(run, timeout=20)
    assert outcome["status"] == "succeeded", outcome
    assert outcome["execution_environment"]["audit-numerics"] == "2.0"
    events = exp.history(run)["events"]
    observation, = (e["payload"] for e in events if e["kind"] == "execution_environment_recorded")
    assert observation["environment"]["audit-numerics"] == "2.0"
    eid, = (e["evaluation_id"] for e in exp.list_evaluations(run, limit=10)["evaluations"])
    assert exp.get_result(run, eid, "version")["value"] == "2.0"
    report = exp.verify(run)
    assert report["ready"] and not report["warnings"], report

    _version(worker_site, "2.1")
    report = exp.verify(run)
    assert report["ready"]
    warning, = (item for item in report["warnings"] if item.get("dependency") == "audit-numerics")
    assert (warning["recorded"], warning["current"]) == ("2.0", "2.1")

    _version(worker_site, "3.0")
    report = exp.verify(run)
    assert not report["ready"] and not report["warnings"]
    issue, = (item for item in report["issues"] if item.get("dependency") == "audit-numerics")
    assert (issue["component"], issue["recorded"], issue["current"], issue["reason"]) == (
        "evaluator", "2.0", "3.0", "Version 3 changes the score representation",
    )


def test_verify_checkpoint_evaluation_rechecks_the_retained_model(project, monkeypatch):
    root, source = project
    (source / "loadable.py").write_text("""
import os
from examples.xor.components.model import ProductLogistic

class Loadable(ProductLogistic):
    def load_state_dict(self, state):
        if os.environ.get("AUTOML_TEST_BROKEN_DECODER") == "1":
            raise ValueError("destination decoder rejects the checkpoint")
        super().load_state_dict(state)
""")
    (source / "train.yaml").write_text(yaml.safe_dump({
        "plan": ["train", "evaluate"],
        "components": {
            "trainer": {"implementation": "examples.xor.components.learning.FullBatch",
                        "settings": {"rounds": 1, "save_every": 1}},
            "evaluator": {"implementation": "examples.xor.components.scoring.Accuracy", "settings": {"split": "test"}},
            "dataset": {"implementation": "examples.xor.components.data.InlineDataset", "settings": {
                "splits": {"train": [[1, 1, 0], [-1, 1, 1]], "test": [[1, 1, 0]]},
            }},
            "model": {"implementation": "loadable.Loadable"},
        },
    }))
    exp = Experiment(root, source=source)
    train = exp.start(exp.branch(), "train.yaml")
    outcome = exp.wait(train, timeout=40)
    assert outcome["status"] == "succeeded", outcome
    point, = (artifact["id"] for artifact in exp.history(train)["artifacts"] if artifact["kind"] == "checkpoint")
    evaluated = exp.start(exp.branch(), evaluate=point)
    outcome = exp.wait(evaluated, timeout=40)
    assert outcome["status"] == "succeeded", outcome
    assert exp.delete_checkpoint(point)["result"] == "deleted"
    assert exp.verify(evaluated)["ready"]
    eid, = (row["evaluation_id"] for row in exp.list_evaluations(evaluated, limit=10)["evaluations"])
    before = exp.tracking_revisions()
    monkeypatch.setenv("AUTOML_TEST_BROKEN_DECODER", "1")
    report = exp.verify(evaluated)
    assert not report["ready"], report
    issue, = (issue for issue in report["issues"] if issue.get("item") == "evaluation_input")
    assert issue["evaluation_id"] == eid and "destination decoder rejects the checkpoint" in issue["reason"]
    assert exp.tracking_revisions() == before

    monkeypatch.delenv("AUTOML_TEST_BROKEN_DECODER")
    (source / "different.py").write_text("ANOTHER_SOURCE = True\n")
    other_source = replay.capture_source(root, source)
    with exp.store.transaction(write=True) as db:
        db.execute(
            "UPDATE events SET payload=json_set(payload, '$.target.model_source_id', ?) "
            "WHERE run_id=? AND kind='evaluation_input_prepared'", (other_source, evaluated),
        )
    report = exp.verify(evaluated)
    assert not report["ready"]
    assert any(issue.get("evaluation_id") == eid and "definitions or source disagree" in issue["reason"]
               for issue in report["issues"])


def test_source_gc_keeps_run_catalog_and_pending_sources(project, monkeypatch):
    root, source = project
    (source / "score.py").write_text("""
from automl.evaluator import Evaluator
class Score(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        return {"complete": True}
""")
    exp, run = _prediction_run(root, source)
    outcome = exp.wait(run, timeout=20)
    assert outcome["status"] == "succeeded", outcome
    monkeypatch.setenv("AUTOML_STORE", str(root))
    dataset = InlineDataset.build({"splits": {"train": [[1, -1, 1]]}}, root=source)
    version = dataset.create_version("catalog-only")
    receipt, = (root / "dataset_catalogs").glob("*.json")
    catalog_only = json.loads(receipt.read_text())["source_id"]

    (source / "unaccepted.py").write_text("RECIPE = True\n")
    recipe_source = replay.capture_source(root, source)
    dataset.register_generated("recipe-only", recipe={"stages": [{
        "component": {"name": "identity", "implementation": "automl.transform.Identity", "settings": {},
                      "source_id": recipe_source, "reproduction_schema": None},
        "input": {"dataset_version": version, "sample_id": "train/0"},
        "applied": True,
        "reproduction": {},
    }]}, content=[1, -1])

    (source / "unaccepted.py").write_text("PENDING = True\n")
    pending = replay.capture_source(root, source)
    (source / "unaccepted.py").write_text("PENDING = False\n")
    orphan = replay.capture_source(root, source)
    catalog = "datasets/pending.sqlite3"
    marker = receipt.parent / (hashlib.sha256(catalog.encode()).hexdigest() + ".pending")
    marker.write_text(json.dumps({"path": catalog, "source_id": pending,
                                  "reader": "examples.xor.components.data.audit_inline",
                                  "implementation": "examples.xor.components.data.InlineDataset"}))
    original_marker = marker.read_bytes()
    expected = {outcome["source_id"]: "referenced", catalog_only: "referenced", recipe_source: "referenced",
                pending: "referenced", orphan: "unreferenced"}
    revision = exp.tracking_revisions()
    preview = exp.gc_sources(quiescent=True)
    assert not preview["issues"], preview
    assert {item["source_id"]: item["status"] for item in preview["sources"]} == expected

    marker.write_text("damaged")
    refused = exp.gc_sources(quiescent=True, apply=True)
    assert refused["issues"]
    assert next(item for item in refused["sources"] if item["source_id"] == orphan)["status"] == "preserved_uncertain"
    marker.write_bytes(original_marker)

    report = exp.gc_sources(quiescent=True, apply=True)
    assert not report["issues"], report
    expected[orphan] = "deleted"
    assert {item["source_id"]: item["status"] for item in report["sources"]} == expected
    assert not (root / "sources" / f"{orphan}.zip").exists()
    assert exp.tracking_revisions() == revision
