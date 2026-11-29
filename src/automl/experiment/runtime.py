"""Run-scoped operations available to trainers and evaluators."""

from __future__ import annotations

import hashlib
import time
import traceback
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from threading import Lock

from automl.evaluator import Evaluator, evaluate
from automl.model import Model

from . import frozen_import, replay
from .config import load_implementation
from .errors import ExperimentError
from .evaluations import EvaluationHistory
from .state import decode_states, encode_states
from .training import TrainingContext


class Interrupted(Exception):
    """A task accepted a stop request and reached a safe stopping point."""


class RunContext(TrainingContext):
    def __init__(self, store, run_id, *, evaluation_id=None, progress=None):
        self.store = store
        self.run_id = run_id
        self.evaluation_id = evaluation_id
        self.progress = dict(progress or {})
        with store.transaction() as db:
            self.record = store.run(db, run_id)
        self.history = EvaluationHistory(store)
        self.last_evaluation = None
        self._executor = None
        self._lock = Lock()
        self._planned_futures = []

    def stop_requested(self):
        with self.store.transaction() as db:
            return self.store.run(db, self.run_id)["stop_requested"]

    def stage(self, name, state, reason=None):
        with self.store.transaction(write=True) as db:
            self.store.stage(db, self.run_id, name, state, reason=reason)

    def log(self, kind, **payload):
        if self.evaluation_id is not None:
            self.history.log_evaluation(self.run_id, self.evaluation_id, kind, **payload)
        else:
            with self.store.transaction(write=True) as db:
                self.store.event(db, self.run_id, kind, payload)

    def save_artifact(self, name, data):
        """Publish one task output and record which evaluation produced it."""
        if not isinstance(data, bytes):
            raise ValueError("save_artifact requires bytes")
        details = {"name": name, "evaluation_id": self.evaluation_id}
        with self.store.transaction(write=True) as db:
            artifact = self.store.artifacts.save(db, self.run_id, "output", {name: data}, details=details)
            self.store.event(db, self.run_id, "artifact_saved", {**details, "artifact_id": artifact})
        return artifact

    def record_result(self, result_id, target, value):
        return self.history.record_result(self.run_id, self.evaluation_id, result_id, target, value)

    def publish_aggregate(self, aggregate_id, value, conditions, provisional, inputs):
        return self.history.publish_aggregate(
            self.run_id, self.evaluation_id, aggregate_id, value, conditions, provisional, inputs,
        )

    def finish_evaluation(self, result, *, evaluation_id=None):
        """Confirm a task report. Missing aggregate IDs can be published and retried."""
        eid = evaluation_id or self.evaluation_id
        complete = result["complete"]
        failure = None
        if not complete:
            failure = result.get("incomplete_reason") or "Evaluation did not meet its completion condition"
        return self.history.finish_evaluation(
            self.run_id, eid, "succeeded" if complete else "failed", complete=complete,
            reason=failure, aggregate_ids=result.get("aggregate_ids", ()), result=result,
        )

    def evaluate(self, components, model=None, **options):
        """Run synchronously and return the task's result, including its completion decision."""
        return self._evaluate(components, model, asynchronous=False, **options)

    def evaluate_async(self, components, model=None, *, planned=None, **options):
        """Freeze this model now, measure it concurrently, and return a Future.

        In a train/evaluate plan this implements the evaluation stage. For a
        validation used only by the trainer, pass planned=False.
        """
        if planned is None:
            planned = "evaluate" in self.record["stages"]
        # Enqueue the first request before any duplicate can queue a waiter
        # ahead of it on the same bounded executor.
        with self._lock:
            return self._evaluate(components, model, asynchronous=True, planned=planned, **options)

    def _evaluate(self, components, model, *, component="evaluator", predictions=None,
                  progress=None, checkpoint=None, selection=None, metric=None,
                  request_id=None, relation=None, source_evaluations=(), reason=None,
                  planned=False, asynchronous=False, model_components=None):
        if planned and "evaluate" not in self.record["stages"]:
            raise ValueError("Planned evaluation requires an evaluate stage")
        if predictions is not None and (model is not None or checkpoint is not None):
            raise ValueError("An evaluation accepts only one model or prediction target")
        progress = deepcopy(progress)
        target = {"component": component, "progress": progress, "selection": selection, "metric": metric}
        models = None
        if model is not None:
            models = model if isinstance(model, Mapping) else {getattr(self, "_model_name", "model"): model}
            target["models"] = list(sorted(models))
        if model_components is not None and (not checkpoint or model is not None or not isinstance(model_components, Mapping)):
            raise ValueError("model_components maps checkpoint model names to configured components")
        source_id = self.record.get("source_id")
        definitions = {}
        if models:
            for name, instance in models.items():
                definition = getattr(instance, "_automl_definition", None)
                if checkpoint and definition is None:
                    raise ValueError("Use a configured model or model_components with a checkpoint")
                definitions[name] = definition or {"implementation": type(instance).__module__ + "." +
                                                   type(instance).__qualname__, "settings": None}
        copy_id = None
        if checkpoint:
            if checkpoint == self.record.get("initial_checkpoint"):
                copy_id = self.record.get("input_checkpoint_artifact")
            with self.store.transaction() as db:
                item = self.store.artifacts.get(db, checkpoint)
                producer = self.store.run(db, item["run_id"])
            names = item["details"].get("model_names", ["model"])
            if model_components is not None:
                if set(model_components) != set(names):
                    raise ValueError("model_components must select a definition for every checkpoint model")
                definitions = {name: components.specs[model_components[name]] for name in names}
            elif not models:
                source_id = producer.get("source_id")
                config = producer["config"]
                if not source_id and producer["id"] != self.run_id:
                    raise ValueError("Checkpoint has no recorded model source. Select model_components explicitly.")
                if source_id:
                    manifest = replay.read_manifest(self.store.root, producer["id"])
                    if (not manifest or manifest.get("source_id") != source_id or
                            producer.get("manifest_sha256", replay.manifest_digest(manifest)) != replay.manifest_digest(manifest)):
                        raise ValueError("Checkpoint model source disagrees with accepted run")
                    config = replay.accepted_config(self.store.root, producer["id"], manifest, config)
                definitions = {name: config["components"][name] for name in names}
            if set(definitions) != set(names):
                raise ValueError("Checkpoint states and selected model names differ")
            target.update(checkpoint_id=checkpoint, source_run=item["run_id"])
            if progress is None:
                progress = target["progress"] = item["details"].get("progress")
            if metric is None:
                target["metric"] = item["details"].get("metric")
        if definitions:
            target.update(model_definitions=definitions, model_source_id=source_id)
        predictions_id = self.record.get("input_predictions_artifact") if planned and not checkpoint else None
        if predictions_id:
            target["input_predictions_artifact"] = predictions_id
            original = self.record.get("prediction_artifact")
            if original:
                target["prediction_artifact"] = original
                with self.store.transaction() as db:
                    target["source_run"] = self.store.artifacts.get(db, original)["run_id"]
            else:
                target["external_input"] = True
        if predictions is not None:
            predictions = bytes(memoryview(predictions))
            target["predictions_sha256"] = hashlib.sha256(predictions).hexdigest()
        spec = components.specs[component]
        conditions = {"component": component, **spec, "split": spec["settings"].get("split"),
                      "source_id": self.record.get("source_id"), "versions": self.record.get("versions", {})}

        def reserve(db, eid):
            if checkpoint and not copy_id:
                self.store.artifacts.acquire(db, checkpoint, f"{self.run_id}:{eid}")

        eid, created = self.history.begin_evaluation(
            self.run_id, target, conditions, request_id=request_id, relation=relation,
            source_evaluations=source_evaluations, reason=reason, on_create=reserve,
        )
        self.last_evaluation = eid
        # Reserve first, even if state_dict() crashes the worker. Freeze before
        # returning to a trainer that may immediately mutate the live weights.
        snapshot = None
        preparation_error = None
        independent = {}
        if models is not None and not checkpoint:
            try:
                if created or self._has_model_fingerprint(eid):
                    snapshot = encode_states({k: m.state_dict() for k, m in models.items()}, {}, progress or {})
                    if created:
                        independent = {k: deepcopy(m) for k, m in models.items() if definitions[k]["settings"] is None}
                    self.history.identify_model(self.run_id, eid, hashlib.sha256(snapshot).hexdigest())
            except Exception as exc:
                if not created:
                    raise
                preparation_error = exc

        def action():
            if not created:
                return self._existing_result(eid)
            if preparation_error is not None:
                failure = str(preparation_error) or type(preparation_error).__name__
                self.history.finish_evaluation(self.run_id, eid, "failed", reason=failure)
                if planned:
                    self._evaluation_failure("failed", failure)
                if checkpoint and not copy_id:
                    with self.store.transaction(write=True) as db:
                        self.store.artifacts.release(db, f"{self.run_id}:{eid}")
                raise preparation_error
            return self._measure(components, component, eid, progress, planned, checkpoint, copy_id,
                                 predictions_id, predictions, definitions, source_id, snapshot, independent)

        if not asynchronous:
            return action()
        if self._executor is None:
            self._executor = ThreadPoolExecutor(thread_name_prefix="automl-evaluate")
        future = self._executor.submit(action)
        future.evaluation_id = eid
        if planned:
            self._planned_futures.append(future)
        return future

    def _has_model_fingerprint(self, evaluation_id):
        """A duplicate compares against the first caller's frozen weights, if available."""
        while True:
            record = self.history.get_evaluation(self.run_id, evaluation_id)
            if "model_sha256" in record["target"]:
                return True
            if record["state"] != "running":
                return False
            time.sleep(0.03)

    def _existing_result(self, evaluation_id):
        while True:
            record = self.history.get_evaluation(self.run_id, evaluation_id)
            if record["state"] == "interrupted":
                raise Interrupted(record["reason"])
            if record["state"] != "running":
                if "result" in record:
                    return {**record["result"], "evaluation_id": evaluation_id}
                raise ExperimentError("execution_failed", record.get("reason") or "Evaluation failed",
                                      evaluation_id=evaluation_id)
            time.sleep(0.03)

    def _save_evaluation_start(self, eid, checkpoint, lease, copy_id, named_models, progress,
                               predictions_id, predictions):
        details = {"stage": "evaluate", "evaluation_id": eid, "checkpoint_id": checkpoint}
        staging = nullcontext(None)
        if named_models:
            actual = encode_states({k: m.state_dict() for k, m in named_models.items()}, {}, progress or {})
            staging = self.store.artifacts.stage(self.run_id, "start_state", {"states": actual}, details=details)
        elif predictions is not None and predictions_id is None:
            staging = self.store.artifacts.stage(self.run_id, "input_predictions", {"predictions": predictions},
                                                 details=details)
        with staging as publish, self.store.transaction(write=True) as db:
            record = self.store.run(db, self.run_id)
            if record["stop_requested"] or record["status"] not in ("accepted", "running"):
                raise Interrupted("Evaluation stopped before publishing its start state")
            artifact_id = publish(db) if publish else predictions_id
            if artifact_id is not None:
                self.store.event(db, self.run_id, "start_state_saved", {**details, "artifact_id": artifact_id})
            if self.store.run(db, self.run_id)["stages"]["evaluate"] == "pending":
                self.store.stage(db, self.run_id, "evaluate", "running")
            self.store.artifacts.release(db, lease)
            if copy_id:
                self.store.artifacts.release(db, self.run_id, checkpoint)

    def _measure(self, components, component, eid, progress, planned, checkpoint, copy_id,
                 predictions_id, predictions, definitions, source_id, snapshot, independent):
        child = RunContext(self.store, self.run_id, evaluation_id=eid, progress=progress)
        lease = f"{self.run_id}:{eid}"
        try:
            if self.stop_requested():
                raise Interrupted("Evaluation stopped before measuring")
            if checkpoint:
                with self.store.transaction() as db:
                    from automl.dataset.usage import validate_commit
                    item = self.store.artifacts.get(db, checkpoint)
                    validate_commit(db, item["run_id"], checkpoint, item["details"])
                    if copy_id:
                        copied = self.store.artifacts.get(db, copy_id)
                        if (copied["run_id"] != self.run_id or copied["kind"] != "input_checkpoint" or
                                copied["details"].get("checkpoint_id") != checkpoint or
                                copied["files"]["states"]["sha256"] != item["files"]["states"]["sha256"]):
                            raise ValueError("Independent evaluation input disagrees with its checkpoint")
                    snapshot = self.store.artifacts.read(db, copy_id or checkpoint, "states")
            named = {}
            model = None
            if snapshot is not None:
                states = decode_states(snapshot)
                if checkpoint and set(states["models"]) != set(definitions):
                    raise ValueError("Checkpoint envelope has different model names")
                for name, state in states["models"].items():
                    spec = definitions[name]
                    if source_id and source_id != self.record.get("source_id"):
                        tree = replay.restore_source(self.store.root, source_id)
                        cls = frozen_import.implementation(tree, source_id, spec["implementation"])
                    elif spec["settings"] is not None:
                        cls = load_implementation(spec["implementation"])
                    else:
                        named[name] = independent[name]
                        continue
                    named[name] = cls.build(deepcopy(spec["settings"]), root=components.root,
                                            mode="restore", state=state)
                model = next(iter(named.values())) if len(named) == 1 else named
            if predictions_id:
                with self.store.transaction() as db:
                    predictions = self.store.artifacts.read(db, predictions_id, "predictions")

            # Release the source as soon as all future reads use the independent copy.
            if planned:
                self._save_evaluation_start(eid, checkpoint, lease, copy_id, named, progress,
                                            predictions_id, predictions)
            elif checkpoint:
                with self.store.transaction(write=True) as db:
                    self.store.artifacts.release(db, lease)
            evaluator = components.create(component, Evaluator)
            result = evaluate(evaluator, components, child, model, predictions=predictions)
            report = child.finish_evaluation(result)
            if planned and not report["complete"]:
                self._evaluation_failure("failed", report["reason"])
            return {**result, "evaluation_id": eid}
        except Exception as exc:
            state = "interrupted" if isinstance(exc, Interrupted) else "failed"
            failure = str(exc) or type(exc).__name__
            details = {}
            if isinstance(exc, ExperimentError) and exc.details.get("missing_aggregate_ids"):
                details = {"missing_aggregate_ids": exc.details["missing_aggregate_ids"], "reported_result": result}
            self.history.finish_evaluation(self.run_id, eid, state, reason=failure, **details)
            if planned:
                self._evaluation_failure(state, failure)
            raise
        finally:
            if checkpoint:
                with self.store.transaction(write=True) as db:
                    self.store.artifacts.release(db, lease)
                    if copy_id:
                        self.store.artifacts.release(db, self.run_id, checkpoint)

    def _evaluation_failure(self, state, reason):
        with self.store.transaction(write=True) as db:
            if state == "interrupted" and self._executor is not None:
                # Another evaluation can still fail before all threads stop.
                return
            if self.store.run(db, self.run_id)["stages"]["evaluate"] in ("pending", "running"):
                self.store.stage(db, self.run_id, "evaluate", state, reason=reason)

    def join_evaluations(self):
        """Wait for in-flight work even after training failed or safely stopped."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        interrupted = None
        for future in self._planned_futures:
            try:
                result = future.result()
                if not result["complete"]:
                    self._evaluation_failure("failed", result.get("incomplete_reason") or "Incomplete evaluation")
            except Interrupted as exc:
                interrupted = str(exc) or "Evaluator reached a safe stopping point"
            except Exception as exc:
                traceback.print_exc()
                self._evaluation_failure("failed", str(exc) or type(exc).__name__)
        if interrupted:
            self._evaluation_failure("interrupted", interrupted)
        return bool(self._planned_futures)
