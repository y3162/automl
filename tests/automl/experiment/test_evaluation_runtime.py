import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml

from automl.evaluator import Evaluator
from automl.model import Model
from automl.experiment import Components, Experiment, ExperimentError, RunContext
from automl.experiment.store import Store


MOCK = Path(__file__).resolve().parents[3] / "data/mock"


class EarlyReport(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        context.record_result("sample", "sample", 1)
        return {"complete": True, "aggregate_ids": ["mean"]}


def config(implementation, **settings):
    return {"plan": ["evaluate"], "components": {"evaluator": {
        "implementation": implementation, "settings": settings,
    }}}


@pytest.fixture
def store():
    directory = MOCK / "store"
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory, prefix="eval-runtime-") as root:
        try:
            yield Store(root)
        finally:
            # A detached worker materializes its source cache beside the DB.
            shutil.rmtree(MOCK / "work" / Path(root).name, ignore_errors=True)


@pytest.fixture
def task(store):
    resolved = config(f"{__name__}.EarlyReport")
    with store.transaction(write=True) as db:
        run = store.create_run(db, store.create_branch(db), resolved)
    return RunContext(store, run), Components(resolved, root=Path.cwd())


@pytest.mark.parametrize("planned", [False, True])
def test_high_level_return_with_missing_aggregate_fails_immediately(task, planned):
    context, components = task
    request = {"request_id": "validation-9", "predictions": b"1", "planned": planned}
    with pytest.raises(ExperimentError) as error:
        context.evaluate(components, **request)
    evaluation = error.value.details["evaluation_id"]
    summary = context.history.get_evaluation(context.run_id, evaluation)
    assert summary["state"] == "failed" and summary["result_count"] == 1
    assert summary["missing_aggregate_ids"] == ["mean"]
    assert summary["reported_result"]["complete"]
    retry = context.evaluate_async(components, **request)
    assert retry.evaluation_id == evaluation
    with pytest.raises(ExperimentError):
        retry.result(timeout=10)
    context.join_evaluations()


def test_successful_training_closes_an_unfinished_validation(store):
    resolved = config(f"{__name__}.EarlyReport")
    resolved["plan"] = ["train"]
    with store.transaction(write=True) as db:
        run = store.create_run(db, store.create_branch(db), resolved)
        store.stage(db, run, "train", "running")
    context = RunContext(store, run)
    with pytest.raises(ExperimentError) as pending:
        context.evaluate(Components(resolved, Path.cwd()), predictions=b"1", planned=False)
    evaluation = pending.value.details["evaluation_id"]
    with store.transaction(write=True) as db:
        store.stage(db, run, "train", "succeeded")
        store.finish(db, run, "succeeded")
    assert store.status(run)["status"] == "succeeded"
    summary = context.history.get_evaluation(run, evaluation)
    assert summary["state"] == "failed" and summary["complete"] is None
    assert summary["reason"] and summary["result_count"] == 1


def test_snapshot_failure_has_an_evaluation_identity(task):
    class UnreadableModel:
        def __init__(self):
            self.attempts = 0

        def state_dict(self):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("cannot capture live weights")
            return {"weight": 1}

    context, components = task
    model = UnreadableModel()
    options = {"planned": False, "progress": {"step": 3}, "request_id": "measure-3"}
    future = context.evaluate_async(components, model, **options)
    with pytest.raises(RuntimeError, match="cannot capture live weights"):
        future.result(timeout=10)
    evaluation = context.history.get_evaluation(context.run_id, future.evaluation_id)
    assert evaluation["state"] == "failed"
    assert evaluation["complete"] is None and evaluation["result_count"] == 0
    assert evaluation["target"]["progress"] == {"step": 3}
    retry = context.evaluate_async(components, model, **options)
    assert retry.evaluation_id == future.evaluation_id
    with pytest.raises(ExperimentError, match="cannot capture live weights"):
        retry.result(timeout=10)
    assert model.attempts == 1
    context.join_evaluations()


def test_standalone_derived_evaluation_registers_its_sources(store, task):
    previous, _ = task
    source_run = previous.run_id
    source_eval, _ = previous.history.begin_evaluation(source_run, "original", {})
    previous.history.record_result(source_run, source_eval, "row", "input", 6)
    previous.history.finish_evaluation(source_run, source_eval, "succeeded", complete=True)

    directory = MOCK / "work"
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory, prefix="eval-lineage-") as work:
        source = Path(work)
        (source / "src").mkdir()
        (source / "src" / "derived.py").write_text(
            """from automl.evaluator import Evaluator

class Mean(Evaluator):
    uses_saved_measurements = True

    def __init__(self, origin):
        self.origin = origin

    @classmethod
    def evaluation_lineage(cls, settings):
        return {"relation": "reaggregation", "source_evaluations": [settings["origin"]]}

    def evaluate(self, components, context, model, *, predictions=None):
        run_id, evaluation_id = self.origin
        ref = {"kind": "result", "run_id": run_id, "evaluation_id": evaluation_id, "result_id": "row"}
        value = context.history.get_result(run_id, evaluation_id, "row")["value"]
        context.publish_aggregate("mean", value, {}, False, [ref])
        return {"complete": True, "aggregate_ids": ["mean"]}
"""
        )
        (source / "eval.yaml").write_text(yaml.safe_dump(config("derived.Mean", origin=[source_run, source_eval])))
        experiment = Experiment(store.root, source=source)
        run = experiment.start(experiment.branch(), "eval.yaml")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = experiment.status(run, reconcile=True)
            if status["status"] not in ("accepted", "running"):
                break
            time.sleep(0.05)
        assert status["status"] == "succeeded", status
        derived = experiment.list_derived_evaluations(source_run, source_eval, relation="reaggregation", limit=1)
        assert len(derived["evaluations"]) == 1
        evaluation = derived["evaluations"][0]
        assert evaluation["run_id"] == run
        summary = experiment.get_evaluation(run, evaluation["evaluation_id"])
        assert summary["source_evaluations"][0]["evaluation_id"] == source_eval
        assert summary["result_count"] == 0
        assert experiment.get_aggregate(run, evaluation["evaluation_id"], "mean")["value"] == 6


def test_model_snapshot_does_not_lock_another_branch_and_honors_stop(task, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from automl.experiment import artifacts
    from automl.experiment.runtime import Interrupted

    context, _ = task
    with context.store.transaction(write=True) as db:
        context.store.update_run(db, context.run_id, status="running")
        branch = context.store.create_branch(db)
    writing, release = Event(), Event()
    original = artifacts._copy_content

    def blocked(content, destination):
        writing.set()
        assert release.wait(10)
        return original(content, destination)

    monkeypatch.setattr(artifacts, "_copy_content", blocked)
    class Model:
        def state_dict(self):
            return {"value": 3}

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(context._save_evaluation_start, "eid", None, "lease", None,
                             {"model": Model()}, {}, None, None)
        try:
            assert writing.wait(10)
            def other_writer():
                with context.store.transaction(write=True) as db:
                    context.store.create_run(db, branch, {"plan": ["train"]})
                    context.store.update_run(db, context.run_id, stop_requested=True)
            pool.submit(other_writer).result(timeout=3)
        finally:
            release.set()
        with pytest.raises(Interrupted):
            future.result()
    assert not context.store.history(context.run_id)["artifacts"]
    assert context.store.status(context.run_id)["stages"]["evaluate"] == "pending"


class CurrentDefinition(Model):
    def __init__(self, multiplier=2):
        self.weight, self.multiplier = 100, multiplier

    def state_dict(self):
        return {"weight": self.weight}

    def load_state_dict(self, state):
        self.weight = state["weight"]

    def score(self):
        return self.weight * self.multiplier


class ReadAndMutate(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        score = model.score()
        model.weight = -1
        return {"complete": True, "score": score}


def test_checkpoint_restores_foreign_source_or_explicit_definition(store, tmp_path):
    from automl.dataset import usage
    from automl.experiment import replay
    from automl.experiment.state import encode_states
    from automl.model import Model

    source = tmp_path / "project"
    source.mkdir()
    (source / "calc.py").write_text("def scale(weight): return 3 * weight\n")
    path = source / "network.py"
    path.write_text("""
from automl.model import Model
class Network(Model):
    def __init__(self, offset):
        self.offset = offset
    def state_dict(self):
        return {"weight": self.weight}
    def load_state_dict(self, state):
        self.weight = state["weight"]
    def score(self):
        from calc import scale
        from importlib import import_module
        assert scale is import_module("calc").scale
        return self.offset + scale(self.weight)
""")
    source_id = replay.capture_source(store.root, source)
    origin_cfg = {"plan": ["train"], "components": {"model": {
        "implementation": "network.Network", "settings": {"offset": 1}}}}
    manifest = replay.build_manifest(source_id, origin_cfg)
    with store.transaction(write=True) as db:
        origin = store.create_run(db, store.create_branch(db), origin_cfg, source_id=source_id,
                                  manifest_sha256=replay.manifest_digest(manifest))
        data = encode_states({"model": {"weight": 4}}, {}, {"step": 1})
        point = store.artifacts.save(db, origin, "checkpoint", {"states": data}, order=1,
                                    details={"progress": {"step": 1}, "usage_range": 0, "model_names": ["model"]})
        usage.commit(db, origin, point, 0)
        cfg = config(f"{__name__}.ReadAndMutate")
        cfg["components"]["model"] = {"implementation": f"{__name__}.CurrentDefinition",
                                      "settings": {"multiplier": 2}}
        run = store.create_run(db, store.create_branch(db), cfg)
    replay.write_manifest(store.root, origin, manifest)
    (store.root / "runs" / origin / "config.yaml").write_text(yaml.safe_dump(origin_cfg))
    (source / "calc.py").write_text("raise AssertionError('live producer source')\n")
    path.unlink()
    context, components = RunContext(store, run), Components(cfg, source)
    live = components.create("model", Model, mode="new")
    original = context.evaluate(components, checkpoint=point)
    assert original["score"] == 13
    target = context.history.get_evaluation(run, original["evaluation_id"])["target"]
    assert target["model_source_id"] == source_id and target["source_run"] == origin
    assert target["model_definitions"]["model"] == origin_cfg["components"]["model"]
    alternate = context.evaluate(components, live, checkpoint=point)
    assert alternate["score"] == 8
    assert context.evaluate(components, checkpoint=point, model_components={"model": "model"})["score"] == 8
    target = context.history.get_evaluation(run, alternate["evaluation_id"])["target"]
    assert target["model_definitions"]["model"] == cfg["components"]["model"] and target["checkpoint_id"] == point
    assert context.evaluate(components, live)["score"] == 200
    assert live.weight == 100
