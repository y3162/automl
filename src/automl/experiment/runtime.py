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

from . import replay
from .checkpoint_model import checkpoint_model_input, evaluation_checkpoint, evaluation_models
from .errors import ExperimentError
from .evaluations import EvaluationHistory
from .state import encode_states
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
        self._worker_tree = None
        self._lock = Lock()
        self._initial_state_lock = Lock()
        self._initial_state_cache = None
        self._initial_restore_open = True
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
            if self.evaluation_id is not None:
                self.history.require_open(db, self.run_id, self.evaluation_id)
            artifact = self.store.artifacts.save(db, self.run_id, "output", {name: data}, details=details)
            self.store.event(db, self.run_id, "artifact_saved", {**details, "artifact_id": artifact})
        return artifact

    def record_result(self, result_id, target, value, *, transform_stages=None):
        return self.history.record_result(self.run_id, self.evaluation_id, result_id, target, value,
                                          transform_stages=transform_stages)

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
        """Run synchronously and return the task's completion report.

        A keyed live-model request declares expected ``model_input_fingerprints``
        by model name. A replay compares that immutable input selection.
        """
        return self._evaluate(components, model, asynchronous=False, accepted_copy=None, **options)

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
            return self._evaluate(components, model, asynchronous=True, planned=planned,
                                  accepted_copy=None, **options)

    def _evaluate(self, components, model, *, component="evaluator", predictions=None,
                  progress=None, checkpoint=None, selection=None, metric=None,
                  request_id=None, relation=None, source_evaluations=(), reason=None,
                  planned=False, asynchronous=False, model_components=None, accepted_copy=None,
                  prediction_origin=None, model_input_fingerprints=None):
        if planned and "evaluate" not in self.record["stages"]:
            raise ValueError("Planned evaluation requires an evaluate stage")
        if predictions is not None and (model is not None or checkpoint is not None):
            raise ValueError("An evaluation accepts only one model or prediction target")
        if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint):
            raise ValueError("An evaluation checkpoint must be a nonempty ID")
        if model_components is not None and (not checkpoint or model is not None
                                             or not isinstance(model_components, Mapping)):
            raise ValueError("model_components maps checkpoint model names to configured components")
        if prediction_origin is not None and (predictions is None or not isinstance(prediction_origin, Mapping)):
            raise ValueError("prediction_origin describes the known origin of supplied prediction bytes")
        target = {"component": component, "progress": deepcopy(progress), "selection": selection, "metric": metric}
        models = {}
        definitions = {}
        if model is not None:
            models = dict(model) if isinstance(model, Mapping) else {getattr(self, "_model_name", "model"): model}
            if not models or any(not isinstance(name, str) or not name for name in models):
                raise ValueError("An evaluation model mapping needs nonempty names")
            identities = {}
            for name, instance in models.items():
                declared = isinstance(instance, Model)
                definitions[name] = instance.model_definition() if declared else None
                identities[name] = instance.model_identity() if declared else None
                if checkpoint and definitions[name] is None:
                    raise ValueError("Use a configured model or model_components with a checkpoint")
                if request_id is not None and identities[name] is None:
                    raise ValueError("A keyed live-model evaluation requires declared model identity")
            target.update(models=sorted(models), model_definitions=definitions, model_identities=identities)
        if model_input_fingerprints is not None:
            if (not models or checkpoint or not isinstance(model_input_fingerprints, Mapping)
                    or set(model_input_fingerprints) != set(models)
                    or any(not isinstance(value, str) or not value for value in model_input_fingerprints.values())):
                raise ValueError("model_input_fingerprints must identify every live model state")
            target["model_input_fingerprints"] = dict(model_input_fingerprints)
        elif models and not checkpoint and request_id is not None:
            raise ValueError("A keyed live-model evaluation requires model_input_fingerprints")
        if checkpoint:
            target["checkpoint_id"] = checkpoint
            if model_components is not None:
                target["model_components"] = dict(model_components)
        if accepted_copy is not None:
            if (not planned or self.record.get("mode") != "evaluate"
                    or checkpoint != self.record.get("initial_checkpoint")
                    or accepted_copy != self.record.get("input_checkpoint_artifact")):
                raise ValueError("Prepared input does not belong to this planned evaluation")
            target["input_checkpoint_artifact"] = accepted_copy
        predictions_id = self.record.get("input_predictions_artifact") if planned and not checkpoint else None
        if predictions_id:
            if predictions is not None or model is not None:
                raise ValueError("This planned evaluation already has an accepted prediction input")
            target["input_predictions_artifact"] = predictions_id
            original = self.record.get("prediction_artifact")
            if original:
                target["prediction_artifact"] = original
                target["source_run"] = self.record.get("prediction_run")
            else:
                target["external_input"] = True
        if predictions is not None:
            predictions = bytes(memoryview(predictions))
            target["predictions_sha256"] = hashlib.sha256(predictions).hexdigest()
            if prediction_origin is not None:
                target["prediction_origin"] = deepcopy(dict(prediction_origin))
        spec = components.specs[component]
        fixed = {**self.record.get("versions", {}), **getattr(components, "fixed_versions", {})}
        conditions = {"component": component, **spec, "split": spec["settings"].get("split"),
                      "source_id": self.record.get("source_id"), "versions": fixed,
                      "components": components.specs}

        def reserve(db, eid):
            if accepted_copy:
                # A run's admitted input copy belongs to one planned evaluation.
                # Retrying its request returns before on_create is invoked.
                previous = db.execute("SELECT 1 FROM evaluations v JOIN events e ON e.id=v.started "
                                      "WHERE v.run_id=? AND v.evaluation_id<>? AND "
                                      "json_extract(e.payload,'$.target.input_checkpoint_artifact')=?",
                                      (self.run_id, eid, accepted_copy)).fetchone()
                if previous:
                    raise ExperimentError("invalid_request", "The admitted evaluation input is already in use",
                                          run_id=self.run_id, artifact_id=accepted_copy)
            elif checkpoint:
                self.store.artifacts.acquire(db, checkpoint, f"{self.run_id}:{eid}")

        eid, created = self.history.begin_evaluation(
            self.run_id, target, conditions, request_id=request_id, planned=planned, relation=relation,
            source_evaluations=source_evaluations, reason=reason, on_create=reserve, prepare_input=True,
        )
        self.last_evaluation = eid
        snapshot = None
        independent = {}
        preparation_error = None
        # A trainer can update live state immediately after scheduling. Capture
        # it here, after acceptance and before returning the Future.
        if created and models and not checkpoint:
            try:
                states = {name: instance.state_dict() for name, instance in models.items()}
                fingerprints = {name: models[name].state_fingerprint(state) for name, state in states.items()
                                if isinstance(models[name], Model)}
                if any(not isinstance(value, str) or not value for value in fingerprints.values()):
                    raise ValueError("Model state fingerprints must be nonempty strings")
                expected = target.get("model_input_fingerprints")
                if expected is not None and fingerprints != expected:
                    raise ExperimentError("invalid_request", "Frozen model state differs from the declared input",
                                          fields=["model_input_fingerprints"], expected=expected, actual=fingerprints)
                snapshot = encode_states(states, {}, target["progress"] or {})
                independent = {name: deepcopy(instance) for name, instance in models.items()
                               if definitions[name] is None}
                self.history.identify_model(self.run_id, eid, hashlib.sha256(snapshot).hexdigest(),
                                            fingerprints=fingerprints or None)
            except Exception as exc:
                preparation_error = exc

        def action():
            if not created:
                return self._existing_result(eid)
            if preparation_error is not None:
                self._fail_evaluation(eid, planned, preparation_error, phase="preparation")
                raise preparation_error
            return self._measure(components, eid, target, planned, predictions, snapshot, independent)

        if not asynchronous:
            return action()
        if self._executor is None:
            self._executor = ThreadPoolExecutor(thread_name_prefix="automl-evaluate")
        future = self._executor.submit(action)
        future.evaluation_id = eid
        if planned:
            self._planned_futures.append(future)
        return future

    def _existing_result(self, evaluation_id):
        while True:
            record = self.history.evaluation_outcome(self.run_id, evaluation_id)
            if record is not None:
                if record["state"] == "interrupted":
                    raise Interrupted(record["reason"])
                if "result" in record:
                    return {**record["result"], "evaluation_id": evaluation_id}
                if error := record.get("error"):
                    raise ExperimentError(error["code"], error["message"], **error["details"])
                raise ExperimentError("execution_failed", record.get("reason") or "Evaluation failed",
                                      evaluation_id=evaluation_id)
            time.sleep(0.03)

    def _save_evaluation_start(self, eid, checkpoint, lease, copy_id, named_models, progress,
                               predictions_id, predictions, *, planned=True, prediction_origin=None):
        details = {"stage": "evaluate", "evaluation_id": eid, "checkpoint_id": checkpoint}
        staging = nullcontext(None)
        if named_models:
            actual = encode_states({k: m.state_dict() for k, m in named_models.items()}, {}, progress or {})
            details.update(source_artifact=copy_id or checkpoint,
                           states_sha256=hashlib.sha256(actual).hexdigest(), states_size=len(actual))
            staging = self.store.artifacts.stage(self.run_id, "start_state", {"states": actual}, details=details)
        elif predictions is not None and predictions_id is None:
            if prediction_origin is not None:
                details["prediction_origin"] = prediction_origin
            staging = self.store.artifacts.stage(self.run_id, "input_predictions", {"predictions": predictions},
                                                 details=details)
        with staging as publish, self.store.transaction(write=True) as db:
            record = self.store.run(db, self.run_id)
            if record["stop_requested"] or record["status"] not in ("accepted", "running"):
                raise Interrupted("Evaluation stopped before publishing its start state")
            artifact_id = publish(db) if publish else predictions_id
            if artifact_id is not None:
                self.store.event(db, self.run_id, "start_state_saved", {**details, "artifact_id": artifact_id})
            kind = "model" if named_models else "predictions" if predictions is not None else "measurements"
            self.history.start_measurement(db, self.run_id, eid, kind, artifact_id)
            if planned and record["stages"]["evaluate"] == "pending":
                self.store.stage(db, self.run_id, "evaluate", "running")
            self.store.artifacts.release(db, lease)
            if copy_id:
                self.store.artifacts.release(db, self.run_id, checkpoint)

    def _resolve_evaluation_input(self, components, target):
        source_id = self.record.get("source_id")
        if not target.get("checkpoint_id"):
            if not target.get("models"):
                return {}
            actual_source = replay.source_id_for_tree(self.store.root, self._worker_tree) if self._worker_tree else None
            return {"model_source_id": actual_source if actual_source == source_id else None}

        with self.store.transaction() as db:
            _, resolved = checkpoint_model_input(self.store, db, self.record, target, components.specs)
            return resolved

    def _measure(self, components, eid, target, planned, predictions, snapshot, independent):
        checkpoint = target.get("checkpoint_id")
        copy_id = target.get("input_checkpoint_artifact")
        predictions_id = target.get("input_predictions_artifact")
        lease = f"{self.run_id}:{eid}"
        phase = "preparation"
        result = None
        try:
            if self.stop_requested():
                raise Interrupted("Evaluation stopped before measuring")
            resolved = self._resolve_evaluation_input(components, target)
            self.history.prepare_input(self.run_id, eid, resolved)
            target = {**target, **resolved}
            source_id = target.get("model_source_id")
            definitions = target.get("model_definitions", {})
            progress = target["progress"]
            child = RunContext(self.store, self.run_id, evaluation_id=eid, progress=progress)
            child._worker_tree = self._worker_tree
            if checkpoint:
                with self.store.transaction() as db:
                    snapshot = evaluation_checkpoint(self.store, db, self.record, checkpoint, copy_id)
            with evaluation_models(snapshot, definitions, source_id=source_id if checkpoint else None,
                                   root=components.root, store=self.store.root, local_tree=self._worker_tree,
                                   independent=independent, identities=target.get("model_identities")) as named:
                if predictions_id:
                    with self.store.transaction() as db:
                        self.store.artifacts.prediction_input(db, self.record)
                        predictions = self.store.artifacts.read(db, predictions_id, "predictions")

                evaluator = components.create(target["component"], Evaluator)

                def start():
                    nonlocal phase
                    self._save_evaluation_start(eid, checkpoint, lease, copy_id, named, progress,
                                                predictions_id, predictions, planned=planned,
                                                prediction_origin=target.get("prediction_origin"))
                    phase = "measurement"

                model = next(iter(named.values())) if len(named) == 1 else named or None
                result = evaluate(evaluator, components, child, model, predictions=predictions, on_start=start)
            report = child.finish_evaluation(result)
            if planned and not report["complete"]:
                self._evaluation_failure("failed", report["reason"])
            return {**result, "evaluation_id": eid}
        except Exception as exc:
            self._fail_evaluation(eid, planned, exc, phase=phase, result=result)
            raise
        finally:
            if checkpoint:
                with self.store.transaction(write=True) as db:
                    self.store.artifacts.release(db, lease)
                    if copy_id:
                        self.store.artifacts.release(db, self.run_id, checkpoint)

    def _fail_evaluation(self, eid, planned, exc, *, phase, result=None):
        state = "interrupted" if isinstance(exc, Interrupted) else "failed"
        failure = str(exc) or type(exc).__name__
        details = {"failure_phase": phase}
        if isinstance(exc, ExperimentError):
            exc.details.setdefault("evaluation_id", eid)
            details["error"] = exc.as_dict()
            if exc.details.get("missing_aggregate_ids"):
                details.update(missing_aggregate_ids=exc.details["missing_aggregate_ids"], reported_result=result)
        self.history.finish_evaluation(self.run_id, eid, state, reason=failure, **details)
        if planned:
            self._evaluation_failure(state, failure)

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
