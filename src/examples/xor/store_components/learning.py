"""Train XOR models and validate the saved state at selected round boundaries."""

import json
import math
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from automl import runtime
from automl.experiment.state import decode_states, encode_states, json_bytes

from ..components.features import feature_array, sample_label
from ..components.learning import FullBatch as _FullBatch
from ..components.learning import MiniBatch as _MiniBatch
from .model import read_checkpoint


def _names(value, field):
    if value is not None and (
        not isinstance(value, list) or any(not isinstance(name, str) or not name for name in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{field} must be null or a list of distinct nonempty names")
    return value


def _model_state_digest(models):
    return sha256(encode_states(models, {}, {})).hexdigest()


def _matches_validation_origin(checkpoint, evaluation, state):
    """Follow a retained validation result through checkpoints saved without a new round."""
    evaluated_id = evaluation["input_checkpoint_id"]
    if evaluation["input_kind"] != "checkpoint" or evaluated_id is None:
        return False
    rounds = evaluation["ordinal"]
    ancestor = None
    while checkpoint["checkpoint_id"] > evaluated_id:
        progress = checkpoint.get("progress")
        if (checkpoint["ordinal"] != rounds or checkpoint["checkpoint_extents"]
                or not isinstance(progress, dict)
                or progress.get("validation_evaluation_id") != evaluation["evaluation_id"]):
            return False
        run_id = checkpoint["run_id"]
        run, = runtime.read("runs", after=run_id - 1, through=run_id, limit=1).payload["runs"]
        parent_id = run["link_checkpoint_id"]
        if run["link_kind"] != "continuation" or not evaluated_id <= parent_id < checkpoint["checkpoint_id"]:
            return False
        ancestor = runtime.read("checkpoint", checkpoint_id=parent_id)
        checkpoint = ancestor.payload
        if checkpoint["run_id"] != run["origin_run_id"]:
            return False
    if (checkpoint["checkpoint_id"], checkpoint["run_id"], checkpoint["ordinal"]) != (
            evaluated_id, evaluation["run_id"], rounds):
        return False
    if ancestor is None:
        return True
    content = ancestor.blobs.get(checkpoint["state_digest"])
    if content is not None:
        return decode_states(content)["models"] == state["models"]
    progress = checkpoint["progress"]
    if "model_state_digest" in progress:
        return progress["model_state_digest"] == _model_state_digest(state["models"])
    # A copied boundary can also prove equality to a deleted, older canonical checkpoint.
    original = encode_states(state["models"], state["training"], progress)
    return sha256(original).hexdigest() == checkpoint["original_state_digest"]


def _recorded_binary_score(report, metric):
    """Derive either shipped binary classification rate from the retained counts."""
    count, correct = report.get("count"), report.get("correct")
    if type(count) is int and type(correct) is int and count > 0 and 0 <= correct <= count:
        return correct / count if metric == "accuracy" else (count - correct) / count
    return None


def _saved_validation(checkpoint, progress, state):
    """Recover the XOR scoring outcome for this boundary, if it was recorded."""
    if not progress["validation_scheduled"]:
        return None, None

    source = progress.get("validation_evaluation_id")
    evaluation_id = source
    if evaluation_id is None:
        rows = runtime.read("evaluations", run_id=checkpoint["run_id"]).payload["evaluations"]
        evaluation_id = next((row["evaluation_id"] for row in rows
                              if row["ordinal"] == progress["rounds"]
                              and row["input_checkpoint_id"] == checkpoint["checkpoint_id"]), None)
    if evaluation_id is None:
        return None, None

    evaluation = runtime.read("evaluation", evaluation_id=evaluation_id).payload
    if source is not None and (
            evaluation["ordinal"] != progress["rounds"]
            or not _matches_validation_origin(checkpoint, evaluation, state)):
        raise ValueError(f"XOR evaluation {source} does not match checkpoint validation history")
    for aggregate in evaluation["aggregates"]:
        value = aggregate["value"]
        if (evaluation["ordinal"] == progress["rounds"] and aggregate["ordinal"] == 0
                and isinstance(value, dict) and value.get("validation") is True):
            return evaluation_id, value
    if source is not None:
        raise ValueError("XOR checkpoint refers to a missing validation outcome")
    return None, None


class FullBatch:
    algorithm = _FullBatch

    def __init__(self, settings):
        settings = settings.copy()
        self.final_evaluators = _names(settings.pop("final_evaluators", None), "final_evaluators")
        self.retain_parameters = _names(settings.pop("retain_parameters", None), "retain_parameters")
        self.training = self.algorithm(**self.algorithm.resolve_settings(settings, Path.cwd()))

    def _restore(self, model, transform, rng):
        relation = runtime.link()
        new_progress = {"rounds": 0, "validation_scheduled": False}
        if relation is None:
            return new_progress, None
        if relation["link_kind"] == "initialization":
            inputs = relation["initialization_inputs"]
            if len(inputs) != 1 or inputs[0]["component_name"] != "model":
                raise ValueError("XOR initialization requires one input for the model component")
            _, state = read_checkpoint(inputs[0]["checkpoint_id"])
            model.initialize_from(state["models"]["model"], retain=self.retain_parameters)
            return new_progress, None

        checkpoint, state = read_checkpoint(relation["link_checkpoint_id"])
        training = state["training"]
        progress = state["progress"]
        self.training.validate_resume(training, progress)
        if type(progress.get("validation_scheduled")) is not bool:
            raise ValueError("XOR checkpoint must record its validation schedule")
        model.load_state_dict(state["models"]["model"])
        rng.bit_generator.state = training["rng"]
        self.training.restore_transform_states(training, transform=transform)
        evaluation_id, report = _saved_validation(checkpoint, progress, state)
        if evaluation_id is not None:
            progress["validation_evaluation_id"] = evaluation_id
        return progress, report

    def run(self, components):
        version_id, samples = components["dataset"].open_split("train")
        if not samples:
            raise ValueError("XOR training split is empty")
        ids = [sample.sample_id for sample in samples]
        features = feature_array([sample.data for sample in samples])
        labels = np.array([sample_label(sample) for sample in samples])
        model = components["model"]
        # Keep the configured transform available for an independent scoring pass.
        transform = deepcopy(components.get("transform"))
        validator = components.get("validation")
        rng = np.random.default_rng(self.training.seed)
        progress, restored_validation = self._restore(model, transform, rng)
        completed = progress["rounds"]
        position = batch = 0
        latest = best = best_rank = saved_round = None

        def record_batch(sample_ids, details):
            nonlocal position, batch
            batch += 1
            conditions = {"round": details["round"], "batch": batch}
            if details.get("transform_stages"):
                stage, = details["transform_stages"]
                conditions["transform"] = {"component_name": "transform", "conditions": stage["reproduction"]}
            for index, sample_id in enumerate(sample_ids):
                position += 1
                runtime.record_usage(0, position, version_id, sample_id, {**conditions, "batch_index": index})

        def save():
            nonlocal latest, saved_round
            training = self.training.checkpoint_transform_states(
                {"rounds": completed, "rng": rng.bit_generator.state}, transform=transform,
            )
            training = json.loads(json_bytes(training))
            self.training.validate_resume(training, progress)
            if transform is not None and transform.stateful:
                # Continuation imports the checkpoint into a fresh transform.
                self.training.restore_transform_states(training, transform=deepcopy(components["transform"]))
            models = {"model": model.state_dict()}
            saved_progress = progress | {"model_state_digest": _model_state_digest(models)}
            state = encode_states(models, training, saved_progress)
            extents = [{"process": 0, "end_position": position}] if position else []
            latest = runtime.record_checkpoint(completed, saved_progress, state, extents)
            saved_round = completed

        def apply_validation(report, *, new_result):
            nonlocal best, best_rank
            if not report["complete"]:
                return False
            metric = self.training.selection_metric
            score = report.get(metric)
            if (score is None and not new_result and metric in ("accuracy", "error_rate")
                    and report.get("metric") in ("accuracy", "error_rate")):
                score = _recorded_binary_score(report, metric)
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError(f"invalid validation score for {self.training.selection_metric!r}")
            rank = -score if self.training.minimize else score
            if new_result and (best_rank is None or rank > best_rank):
                best, best_rank = latest, rank
            target = self.training.target_score
            return target is not None and rank >= (-target if self.training.minimize else target)

        def validate():
            evaluation_id = runtime.record_evaluation(completed, checkpoint_id=latest)
            report = runtime.call_evaluator(
                "validation", validator.score, components, evaluation_id=evaluation_id, validation=True,
            )
            return apply_validation(report, new_result=True)

        def stop_at_boundary():
            if runtime.stop_requested():
                if saved_round != completed:
                    save()
                raise runtime.Interrupted("XOR training stopped at a round boundary")

        reached = False
        if completed:
            save()
            if validator is not None and progress["validation_scheduled"]:
                reached = (validate() if restored_validation is None
                           else apply_validation(restored_validation, new_result=False))
        while completed < self.training.rounds and not reached:
            stop_at_boundary()
            batch = 0
            loss = self.training.update_round(
                model, transform, version_id, features, labels, ids, rng, completed + 1, record_batch,
            )
            completed += 1
            scheduled = completed % self.training.save_every == 0 or completed == self.training.rounds
            progress = {"rounds": completed, "loss": loss,
                        "validation_scheduled": scheduled and validator is not None}
            stop_at_boundary()
            if scheduled:
                save()
                if progress["validation_scheduled"]:
                    reached = validate()

        if self.final_evaluators is None:
            return None
        checkpoint_id = best if self.training.final_checkpoint == "best" else latest
        if checkpoint_id is None:
            return {"skipped": "no complete validation result"}
        return {"checkpoint_id": checkpoint_id, "evaluators": self.final_evaluators}


class MiniBatch(FullBatch):
    algorithm = _MiniBatch
