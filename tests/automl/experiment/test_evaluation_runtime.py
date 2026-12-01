import importlib
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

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


class UnreadableModel(Model):
    def __init__(self):
        self.attempts = 0

    def state_dict(self):
        self.attempts += 1
        if self.attempts == 1:
            raise RuntimeError("cannot capture live weights")
        return {"weight": 1}

    def load_state_dict(self, state):
        pass


def test_snapshot_failure_has_an_evaluation_identity(task):
    context, components = task
    model = UnreadableModel.build({}, root=components.root, mode="new")
    options = {"planned": False, "progress": {"step": 3}, "request_id": "measure-3",
               "model_input_fingerprints": {"model": model.state_fingerprint({"weight": 1})}}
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
        assert model.state_dict()["weight"] == -1
        return {"complete": True, "score": score}


def _model_checkpoint(store, project, definition, state):
    from automl.dataset import usage
    from automl.experiment import replay
    from automl.experiment.state import encode_states

    cfg = {"plan": ["train"], "components": {"model": definition}}
    source_id = replay.capture_source(store.root, project)
    manifest = replay.build_manifest(source_id, cfg)
    data = encode_states({"model": state}, {}, {"step": 1})
    with store.transaction(write=True) as db:
        origin = store.create_run(db, store.create_branch(db), cfg, source_id=source_id,
                                  manifest_sha256=replay.manifest_digest(manifest))
        point = store.artifacts.save(db, origin, "checkpoint", {"states": data}, order=1,
                                    details={"progress": {"step": 1}, "usage_range": 0, "model_names": ["model"]})
        usage.commit(db, origin, point, 0)
    replay.write_manifest(store.root, origin, manifest)
    (store.root / "runs" / origin / "config.yaml").write_text(yaml.safe_dump(cfg))
    return origin, point, source_id


def test_checkpoint_restores_foreign_source_or_explicit_definition(store, tmp_path, monkeypatch):
    source = tmp_path / "project"
    source.mkdir()
    (source / "calc.py").write_text("def scale(weight): return 3 * weight\n")
    package = source / "network_pkg"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "adjust.py").write_text("OFFSET = 2\n")
    path = package / "network.py"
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
        import calc
        from calc import scale
        from importlib import import_module
        import importlib.util
        from .adjust import OFFSET
        assert calc.scale is scale is import_module("calc").scale is importlib.import_module("calc").scale
        return self.offset + scale(self.weight) + OFFSET
""")
    (source / "read_score.py").write_text(
        "from automl.evaluator import Evaluator\n"
        "class ReadScore(Evaluator):\n"
        "    def evaluate(self, components, context, model, *, predictions=None):\n"
        "        return {'complete': True, 'score': model.score()}\n"
    )
    definition = {"implementation": "network_pkg.network.Network", "settings": {"offset": 1}}
    origin, point, source_id = _model_checkpoint(store, source, definition, {"weight": 4})
    with store.transaction(write=True) as db:
        cfg = config(f"{__name__}.ReadAndMutate")
        cfg["components"]["model"] = {"implementation": f"{__name__}.CurrentDefinition",
                                      "settings": {"multiplier": 2}}
        run = store.create_run(db, store.create_branch(db), cfg, mode="evaluate", initial_checkpoint=point,
                               initial_checkpoint_run=origin, initial_state_kind="checkpoint", checkpoint_reference=point)
        identity = store.artifacts.input_identity(store.artifacts.get(db, point), point, store.run(db, origin))
        data = store.artifacts.read(db, point, "states")
        copied = store.artifacts.save(db, run, "input_checkpoint", {"states": data}, details=identity)
        store.update_run(db, run, input_checkpoint_artifact=copied)
    (source / "calc.py").write_text("def scale(weight): return 99\n")
    (package / "adjust.py").write_text("OFFSET = 9\n")
    monkeypatch.syspath_prepend(str(source))
    path.unlink()
    context, components = RunContext(store, run), Components(cfg, source)
    live = components.create("model", Model, mode="new")
    original = context.evaluate(components, checkpoint=point, request_id="internal")
    assert original["score"] == 15
    target = context.history.get_evaluation(run, original["evaluation_id"])["target"]
    assert target["model_source_id"] == source_id and target["source_run"] == origin
    assert target["model_definitions"]["model"] == definition
    # A Python caller can inspect and evaluate the matching frozen revision
    # without running inside that revision's worker interpreter.
    same_config = config("read_score.ReadScore")
    with store.transaction(write=True) as db:
        same_run = store.create_run(db, store.create_branch(db), same_config, source_id=source_id)
    same = RunContext(store, same_run).evaluate(Components(same_config, source), checkpoint=point)
    assert same["score"] == original["score"]
    alternate = context.evaluate(components, live, checkpoint=point)
    assert alternate["score"] == 8
    assert context.evaluate(components, checkpoint=point, model_components={"model": "model"})["score"] == 8
    target = context.history.get_evaluation(run, alternate["evaluation_id"])["target"]
    assert target["model_definitions"]["model"] == cfg["components"]["model"] and target["checkpoint_id"] == point
    assert context.evaluate(components, live)["score"] == 200
    assert live.weight == 100

    assert store.artifacts.delete(point)["result"] == "deleted"
    assert context.evaluate(components, checkpoint=point, request_id="internal") == original
    with pytest.raises(ExperimentError) as deleted:
        context.evaluate(components, checkpoint=point, request_id="new")
    assert deleted.value.details["checkpoint_state"] == "deleted"
    with pytest.raises(TypeError, match="accepted_copy"):
        context.evaluate(components, checkpoint=point, planned=True, accepted_copy=copied)
    # The already-admitted evaluate stage can still restore its independent copy.
    from automl.experiment.worker import _evaluate_stage

    _evaluate_stage(context, components, train_result=None, parallel=False)
    assert store.status(run)["stages"]["evaluate"] == "succeeded"
    evaluation = context.history.get_evaluation(run, context.last_evaluation)
    assert evaluation["result"]["score"] == 15
    assert evaluation["target"]["input_checkpoint_artifact"] == copied
    assert evaluation["target"]["checkpoint_id"] == point


class ReadImportedValues(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        from pkgutil import resolve_name

        import numpy as np

        assert not callable(model)
        features = np.array([2, 6], dtype=np.float32)
        shifted, first = model.shift(features, delta=np.float32(0.25))
        assert shifted.dtype == features.dtype and type(first) is np.float32
        np.testing.assert_array_equal(shifted, [2.25, 6.25])
        assert first == 2
        with pytest.raises(ValueError, match="retry this sample"):
            model.values()
        return {"complete": True, "saved": model.values(), "caller": resolve_name("review_helper.VALUE"),
                "report": model.initialization_report}


class CatchModelTransferError(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        try:
            model.items.append("local")
        except RuntimeError:
            pass
        return {"complete": True}


@pytest.fixture
def import_probe(store, tmp_path, monkeypatch):
    producer, caller = tmp_path / "producer", tmp_path / "caller"
    producer.mkdir()
    caller.mkdir()
    (producer / "network.py").write_text("""
from automl.model import Model

class Network(Model):
    initialization_report = "saved"

    def shift(self, values, *, delta):
        return values + delta, values[0]

    def state_dict(self):
        return {"delegated_only": self.delegated_only}

    def load_state_dict(self, state):
        self.delegated_only = state["delegated_only"]
        self.first_attempt = True
        self.items = []

    def values(self):
        if self.first_attempt:
            self.first_attempt = False
            raise ValueError("retry this sample")
        from pkgutil import resolve_name
        delegated = resolve_name("review_helper.VALUE")
        if self.delegated_only:
            return [delegated]
        import review_helper
        from importlib.metadata import EntryPoint
        entry = EntryPoint("value", "review_helper:VALUE", "test")
        return [review_helper.VALUE, delegated, entry.load()]
""")

    def capture(value):
        helper = producer / "review_helper.py"
        if value is None:
            helper.unlink(missing_ok=True)
        else:
            helper.write_text(f"VALUE = {value}\n")
        return _model_checkpoint(store, producer, {"implementation": "network.Network", "settings": {}},
                                 {"delegated_only": value is None})

    monkeypatch.syspath_prepend(str(caller))
    # Restore the original caller cache entry (including an absent entry) at teardown.
    monkeypatch.setitem(sys.modules, "review_helper", None)

    def load_caller(value):
        (caller / "review_helper.py").write_text(f"VALUE = {value}\n")
        sys.modules.pop("review_helper")
        importlib.invalidate_caches()
        module = importlib.import_module("review_helper")
        assert module.VALUE == value
        return module

    cfg = config(f"{__name__}.ReadImportedValues")
    cfg["components"]["catch_error"] = {"implementation": f"{__name__}.CatchModelTransferError", "settings": {}}
    with store.transaction(write=True) as db:
        run = store.create_run(db, store.create_branch(db), cfg)
    return RunContext(store, run), Components(cfg, caller), capture, load_caller


def _assert_import_evaluation(context, result, checkpoint, *, saved, caller):
    origin, point, source_id = checkpoint
    assert result["complete"] and result["report"] == "saved"
    assert result["saved"] == [saved] * 3 and result["caller"] == caller
    record = context.history.get_evaluation(context.run_id, result["evaluation_id"])
    assert record["state"] == "succeeded" and record["complete"] is True
    assert record["target"]["checkpoint_id"] == point and record["target"]["source_run"] == origin
    assert record["target"]["model_source_id"] == source_id


def test_checkpoint_keeps_delegated_imports_in_producer_source(import_probe):
    context, components, capture, load_caller = import_probe
    checkpoint = capture(3)
    ids = []
    for value in (3, 99):
        module = load_caller(value)
        result = context.evaluate(components, checkpoint=checkpoint[1], request_id=f"caller-{value}")
        _assert_import_evaluation(context, result, checkpoint, saved=3, caller=value)
        assert sys.modules["review_helper"] is module
        ids.append(result["evaluation_id"])
    assert ids[0] != ids[1]


def test_checkpoint_missing_delegated_import_preserves_caller_and_other_versions(import_probe):
    context, components, capture, load_caller = import_probe
    checkpoints = [capture(3), capture(7)]
    origin, missing, source_id = capture(None)
    caller = load_caller(99)
    path, finders = list(sys.path), list(sys.meta_path)
    with pytest.raises(RuntimeError, match="review_helper"):
        context.evaluate(components, checkpoint=missing, request_id="missing")
    failed = context.history.get_evaluation(context.run_id, context.last_evaluation)
    assert failed["state"] == "failed" and not failed["complete"] and "review_helper" in failed["reason"]
    assert failed["target"]["checkpoint_id"] == missing and failed["target"]["source_run"] == origin
    assert failed["target"]["model_source_id"] == source_id
    assert sys.modules["review_helper"] is caller and sys.path == path and sys.meta_path == finders

    ready = Barrier(2)

    def read(checkpoint):
        ready.wait(timeout=10)
        return context.evaluate(components, checkpoint=checkpoint[1], request_id=checkpoint[1])

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(read, checkpoints))
    for result, checkpoint, value in zip(results, checkpoints, (3, 7), strict=True):
        _assert_import_evaluation(context, result, checkpoint, saved=value, caller=99)
    assert sys.modules["review_helper"] is caller and sys.path == path and sys.meta_path == finders


def test_checkpoint_unshareable_attribute_fails_even_if_evaluator_catches_error(import_probe):
    context, components, capture, _ = import_probe
    origin, point, source_id = capture(3)
    with pytest.raises(RuntimeError, match="attribute model.items"):
        context.evaluate(components, component="catch_error", checkpoint=point)
    record = context.history.get_evaluation(context.run_id, context.last_evaluation)
    assert record["state"] == "failed" and not record["complete"] and "attribute model.items" in record["reason"]
    assert record["target"]["checkpoint_id"] == point and record["target"]["source_run"] == origin
    assert record["target"]["model_source_id"] == source_id


def test_accepted_checkpoint_request_is_resolved_before_preparing_inputs(import_probe):
    context, components, capture, load_caller = import_probe
    origin, point, _ = capture(3)
    load_caller(99)
    first = context.evaluate(components, checkpoint=point, request_id="original")
    assert first["saved"] == [3, 3, 3]
    manifest = context.store.root / "runs" / origin / "replay.json"
    absent = manifest.with_suffix(".away")
    manifest.rename(absent)
    try:
        other = RunContext(context.store, context.run_id)
        assert other.evaluate(components, checkpoint=point, request_id="original") == first
        with pytest.raises(ExperimentError) as conflict:
            other.evaluate(components, checkpoint=point, request_id="original", progress={"step": 8})
        assert conflict.value.code == "invalid_request" and conflict.value.details["fields"] == ["target"]
        with pytest.raises(ExperimentError, match="manifest") as failed:
            other.evaluate(components, checkpoint=point, request_id="fault")
        failure_id = failed.value.details["evaluation_id"]
        assert failure_id != first["evaluation_id"]
        evaluation = other.history.get_evaluation(other.run_id, failure_id)
        assert evaluation["target"]["checkpoint_id"] == point
        assert evaluation["state"] == "failed" and evaluation["failure_phase"] == "preparation"
        assert evaluation["measurement"] is None and evaluation["result_count"] == 0
        with context.store.transaction() as db:
            assert not db.execute("SELECT 1 FROM checkpoint_users WHERE user=?",
                                  (f"{other.run_id}:{failure_id}",)).fetchone()
    finally:
        absent.rename(manifest)

    with pytest.raises(ExperimentError, match="manifest") as replayed:
        context.evaluate(components, checkpoint=point, request_id="fault")
    assert replayed.value.as_dict() == failed.value.as_dict()
    recovered = context.evaluate(components, checkpoint=point, request_id="after-fault")
    assert recovered["saved"] == [3, 3, 3]
    assert recovered["evaluation_id"] not in (failure_id, first["evaluation_id"])


class PredictionScore(Evaluator):
    def evaluate(self, components, context, model, *, predictions=None):
        context.record_result("one", {"sample_id": "one"}, int(predictions))
        return {"complete": True}


def test_internal_prediction_measurement_retains_exact_bytes_and_known_origin(store, tmp_path):
    cfg = config(f"{__name__}.PredictionScore")
    cfg["plan"] = ["train"]
    with store.transaction(write=True) as db:
        run = store.create_run(db, store.create_branch(db), cfg)
    context = RunContext(store, run)
    components = Components(cfg, tmp_path)
    source = tmp_path / "numbers.txt"
    source.write_bytes(b"007\n")
    options = {"request_id": "score", "planned": False, "predictions": source.read_bytes(),
               "prediction_origin": {"kind": "external_file", "path": "numbers.txt"}}
    result = context.evaluate(components, **options)
    source.unlink()
    assert context.evaluate(components, **options) == result
    eid = result["evaluation_id"]
    reopened = Experiment(store.root, source=tmp_path, read_only=True)
    assert reopened.read_evaluation_predictions(run, eid) == b"007\n"
    summary = reopened.get_evaluation(run, eid)
    assert summary["measurement"]["input_kind"] == "predictions"
    assert summary["prediction_origin"] == options["prediction_origin"]
    artifact, = reopened.history(run)["artifacts"]
    assert summary["measurement"]["input_artifact"] == artifact["id"]
    assert artifact["kind"] == "input_predictions" and artifact["details"]["evaluation_id"] == eid
    measured = reopened.get_result(run, eid, "one")
    assert measured["value"] == 7
    assert "transform_stages" not in measured

    assert store.verify(run)["ready"]
    with store.transaction(write=True) as db:
        db.execute("DELETE FROM artifacts WHERE id=?", (artifact["id"],))
    assert context.evaluate(components, **options) == result
    with pytest.raises(ExperimentError) as missing:
        reopened.read_evaluation_predictions(run, eid)
    assert missing.value.details["artifact_id"] == artifact["id"]
    assert any(i["item"] == "evaluation_input" and i["evaluation_id"] == eid and i["artifact_id"] == artifact["id"]
               for i in store.verify(run)["issues"])


def test_internal_measurement_cannot_fulfill_planned_request(store):
    cfg = config(f"{__name__}.PredictionScore")
    with store.transaction(write=True) as db:
        run = store.create_run(db, store.create_branch(db), cfg)
    context = RunContext(store, run)
    components = Components(cfg, Path.cwd())
    options = {"predictions": b"1", "request_id": "measure"}
    internal = context.evaluate(components, **options)
    assert context.evaluate(components, planned=False, **options) == internal
    # In this plan evaluate_async defaults to planned=True.
    with pytest.raises(ExperimentError) as conflict:
        context.evaluate_async(components, **options)
    assert conflict.value.details["fields"] == ["planned"]
    with pytest.raises(ExperimentError) as changed:
        context.evaluate(Components(cfg, Path.cwd(), versions={"reference": "v2"}), **options)
    assert changed.value.details["fields"] == ["conditions"]
    assert store.status(run)["stages"]["evaluate"] == "pending"

    with pytest.raises(ExperimentError, match="has not started"):
        context.stage("evaluate", "succeeded")
    reserved, _ = context.history.begin_evaluation(run, {}, {}, planned=True, request_id="abandoned")
    with pytest.raises(ExperimentError, match="has not started measuring"):
        context.history.finish_evaluation(run, reserved, "succeeded", complete=True)
    context.history.finish_evaluation(run, reserved, "failed", reason="preparation failed")

    future = context.evaluate_async(components, predictions=b"1", request_id="planned")
    result = future.result(timeout=10)
    assert context.join_evaluations()
    assert result["evaluation_id"] != internal["evaluation_id"]
    completed = context.history.get_evaluation(run, result["evaluation_id"])
    assert completed["planned"] and completed["measurement"]["input_kind"] == "predictions"
    assert completed["measurement"]["input_artifact"]
    assert store.status(run)["stages"]["evaluate"] == "running"
    with pytest.raises(ExperimentError, match="no completed measurement"):
        context.stage("evaluate", "succeeded")
    # verify also rejects an impossible status written outside the stage API.
    with store.transaction(write=True) as db:
        store.update_run(db, run, stages={"evaluate": "succeeded"})
    assert any(i.get("stage") == "evaluate" for i in store.verify(run)["issues"])



def test_verify_matches_measurement_kind_to_reserved_target(store):
    cfg = config(f"{__name__}.PredictionScore")
    with store.transaction(write=True) as db:
        run = store.create_run(db, store.create_branch(db), cfg)
    context = RunContext(store, run)
    context.evaluate(Components(cfg, Path.cwd()), predictions=b"1", planned=True)
    context.stage("evaluate", "succeeded")
    assert store.verify(run)["ready"]

    with store.transaction(write=True) as db:
        db.execute("UPDATE events SET payload=json_set(payload,'$.input_kind','measurements','$.input_artifact',NULL) "
                   "WHERE kind='evaluation_measurement_started' AND run_id=?", (run,))
    report = store.verify(run)
    assert not report["ready"]
    assert any("reserved target" in issue["reason"] for issue in report["issues"])
