"""Train XOR models and validate the saved state at selected round boundaries."""

import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from automl import runtime
from automl.experiment.state import encode_states

from ..components.features import feature_array, sample_label
from ..components.learning import FullBatch as _FullBatch
from ..components.learning import MiniBatch as _MiniBatch
from .model import read_state


def _names(value, field):
    if value is not None and (
        not isinstance(value, list) or any(not isinstance(name, str) or not name for name in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{field} must be null or a list of distinct nonempty names")
    return value


class FullBatch:
    algorithm = _FullBatch

    def __init__(self, settings):
        settings = settings.copy()
        self.final_evaluators = _names(settings.pop("final_evaluators", None), "final_evaluators")
        self.retain_parameters = _names(settings.pop("retain_parameters", None), "retain_parameters")
        self.training = self.algorithm(**self.algorithm.resolve_settings(settings, Path.cwd()))

    def _restore(self, model, transform, rng):
        relation = runtime.link()
        if relation is None:
            return {"rounds": 0}
        state = read_state(relation["link_checkpoint_id"])
        model_state = state["models"]["model"]
        if relation["link_kind"] == "initialization":
            if set(relation["initial_components"]) - {"model"}:
                raise ValueError("XOR can initialize the model component")
            model.initialize_from(model_state, retain=self.retain_parameters)
            return {"rounds": 0}
        training = state["training"]
        self.training.validate_resume(training, state["progress"])
        model.load_state_dict(model_state)
        rng.bit_generator.state = training["rng"]
        self.training.restore_transform_states(training, transform=transform)
        return state["progress"]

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
        progress = self._restore(model, transform, rng)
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
            state = encode_states({"model": model.state_dict()}, training, progress)
            extents = [{"process": 0, "end_position": position}] if position else []
            latest = runtime.record_checkpoint(completed, progress, state, extents)
            saved_round = completed

        def checkpoint_and_validate():
            nonlocal best, best_rank
            save()
            if validator is None:
                return False
            report = validator.score(components, ordinal=completed, checkpoint_id=latest)
            if not report["complete"]:
                return False
            score = report.get(self.training.selection_metric)
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError(f"invalid validation score for {self.training.selection_metric!r}")
            rank = -score if self.training.minimize else score
            if best_rank is None or rank > best_rank:
                best, best_rank = latest, rank
            target = self.training.target_score
            return target is not None and rank >= (-target if self.training.minimize else target)

        try:
            # Resume decisions at a saved boundary using that boundary's weights.
            reached = checkpoint_and_validate() if completed else False
            while completed < self.training.rounds and not reached:
                if runtime.stop_requested():
                    raise runtime.Interrupted("XOR training stopped at a round boundary")
                batch = 0
                loss = self.training.update_round(
                    model, transform, version_id, features, labels, ids, rng, completed + 1, record_batch,
                )
                completed += 1
                progress = {"rounds": completed, "loss": loss}
                if runtime.stop_requested():
                    raise runtime.Interrupted("XOR training stopped at a round boundary")
                if completed % self.training.save_every == 0 or completed == self.training.rounds:
                    reached = checkpoint_and_validate()
        except runtime.Interrupted:
            if saved_round != completed:
                save()
            raise

        if self.final_evaluators is None:
            return None
        checkpoint_id = best if self.training.final_checkpoint == "best" else latest
        if checkpoint_id is None:
            return {"skipped": "no complete validation result"}
        return {"checkpoint_id": checkpoint_id, "evaluators": self.final_evaluators}


class MiniBatch(FullBatch):
    algorithm = _MiniBatch
