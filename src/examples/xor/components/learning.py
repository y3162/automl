"""Full-batch and shuffled mini-batch gradient descent for XOR.

A round is one pass over the training split. Round boundaries retain the shuffle
and any mutable Transform state. Usage positions start again on resume.
"""

from __future__ import annotations

import math

import numpy as np

from automl.experiment.state import json_bytes
from automl.trainer import Trainer, optional_stop_checkpoint
from automl.transform import Transform

from .features import feature_array, require_components, sample_label

# These names can also be used together with the trainers in configuration files.
from .scoring import Accuracy, ErrorRate

__all__ = ["FullBatch", "MiniBatch", "Accuracy", "ErrorRate"]


class FullBatch(Trainer):
    supports_resume = True
    continuation_transforms = ("transform",)

    def __init__(self, rounds: int = 100, rate: float = 0.8, save_every: int = 25,
                 seed: int = 17, selection_metric: str = "accuracy", minimize: bool = False,
                 final_checkpoint: str = "latest", target_score: float | None = None):
        self.rounds = rounds
        self.rate = rate
        self.save_every = save_every
        self.seed = seed
        self.selection_metric = selection_metric
        self.minimize = minimize
        self.final_checkpoint = final_checkpoint
        self.target_score = target_score

    @classmethod
    def resolve_settings(cls, settings, root):
        values = super().resolve_settings(settings, root)
        for key in ("rounds", "save_every", "batch_size"):
            if key in values and (type(values[key]) is not int or values[key] < 1):
                raise ValueError(f"{key} must be a positive integer")
        if type(values["rate"]) not in (int, float) or not math.isfinite(values["rate"]) or values["rate"] <= 0:
            raise ValueError("rate must be finite and positive")
        if type(values["seed"]) is not int or values["seed"] < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(values["selection_metric"], str) or not values["selection_metric"].strip():
            raise ValueError("selection_metric must be a nonempty metric name")
        if type(values["minimize"]) is not bool:
            raise ValueError("minimize must be boolean")
        if values["final_checkpoint"] not in ("latest", "best"):
            raise ValueError("final_checkpoint must be latest or best")
        target = values.get("target_score")
        if target is not None and (type(target) not in (int, float) or not math.isfinite(target)):
            raise ValueError("target_score must be a finite number or null")
        return values

    @classmethod
    def validate_components(cls, implementations):
        require_components(implementations, training=True)
        super().validate_components(implementations)

    def batches(self, size: int, rng):
        yield np.arange(size)

    def validate_resume(self, training_state, progress):
        if not isinstance(training_state, dict) or not isinstance(progress, dict):
            raise ValueError("XOR checkpoint requires training state and progress mappings")
        completed = training_state.get("rounds")
        if type(completed) is not int or not 0 <= completed <= self.rounds:
            raise ValueError("invalid completed round count in XOR training checkpoint")
        if type(progress.get("rounds")) is not int or progress["rounds"] != completed:
            raise ValueError("checkpoint progress does not match the completed round count")
        validation_status = training_state.get("target_status")
        if (validation_status not in (None, "pending", "reached")
                or (validation_status == "reached" and self.target_score is None)):
            raise ValueError("invalid target score status in XOR training checkpoint")
        try:
            saved_rng = training_state["rng"]
            bit_generator = np.random.default_rng(self.seed).bit_generator
            bit_generator.state = saved_rng
            if json_bytes(bit_generator.state) != json_bytes(saved_rng):
                raise ValueError("shuffle generator state changed on restore")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError("invalid XOR shuffle generator state in checkpoint") from exc

    def _train_round(self, context, model, transform, version, features, labels, ids, rng,
                     round_number, position):
        def record_batch(sample_ids, details):
            nonlocal position
            position += 1
            context.add(usage_id=str(position), position=position, sample_ids=sample_ids,
                        dataset_version=version, split="train", batch_id=str(position), details=details)

        loss = self.update_round(model, transform, version, features, labels, ids, rng,
                                 round_number, record_batch)
        return position, loss

    def update_round(self, model, transform, version, features, labels, ids, rng,
                     round_number, record_batch):
        """Update in batch order and pass each batch's actual inputs to the caller."""
        scale = scaled_total = 0.0
        for batch in self.batches(len(ids), rng):
            inputs = features[batch]
            details = {"round": round_number}
            sample_ids = [ids[i] for i in batch]
            if transform is not None:
                transformed, stage = transform.apply_stage(
                    inputs, input={"dataset_version": version, "sample_ids": sample_ids},
                )
                inputs = feature_array(transformed)
                if len(inputs) != len(batch):
                    raise ValueError(f"XOR transform changed the number of samples in batch {sample_ids}")
                details["transform_stages"] = [stage]
            loss = model.update(inputs, labels[batch], self.rate)
            if not math.isfinite(loss):
                raise ValueError(f"non-finite XOR training loss at round {round_number}")
            record_batch(sample_ids, details)
            # Keep the weighted sum in units of the largest batch loss seen.
            if abs(loss) > scale:
                scaled_total *= scale / abs(loss)
                scale = abs(loss)
            if scale:
                scaled_total += (loss / scale) * len(batch)
        mean_loss = (scaled_total / len(ids)) * scale
        if not math.isfinite(mean_loss):
            raise ValueError(f"non-finite XOR mean training loss at round {round_number}")
        return mean_loss

    def _validate(self, components, context, model, completed):
        if "validation" not in components:
            return None, None
        result = context.evaluate(components, model, component="validation", progress={"rounds": completed})
        if not result["complete"]:
            return None, None
        score = result[self.selection_metric]
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"invalid validation score for {self.selection_metric!r}")
        metric = {"name": self.selection_metric, "direction": "min" if self.minimize else "max",
                  "evaluation_id": context.last_evaluation}
        return score, metric

    def train(self, components, context, *, start_method):
        from automl.experiment.runtime import Interrupted

        version, dataset = context.open_dataset(components)
        samples = list(dataset.iter_samples(split="train"))
        if not samples:
            raise ValueError("XOR training split is empty")
        ids = [sample.sample_id for sample in samples]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate sample ID in XOR training split")
        features = feature_array([sample.data for sample in samples])
        labels = np.array([sample_label(sample) for sample in samples])
        transform = components.create("transform", Transform) if "transform" in components else None
        model = context.prepare_model(components)
        rng = np.random.default_rng(self.seed)
        completed = 0
        validation_status = None
        if start_method == "resume":
            initial = context.initial_states()
            state = initial["training"]
            self.validate_resume(state, initial["progress"])
            completed = state["rounds"]
            rng.bit_generator.state = state["rng"]
            validation_status = state.get("target_status")
            self.restore_transform_states(state, transform=transform)
        elif start_method != "new":
            raise ValueError(f"unknown XOR training start method {start_method!r}")

        def training_state():
            state = {"rounds": completed, "rng": rng.bit_generator.state}
            if validation_status is not None:
                state["target_status"] = validation_status
            return self.checkpoint_transform_states(state, transform=transform)

        position = 0
        score = metric = latest = None

        def snapshot():
            return dict(model_state=model.state_dict(), training_state=training_state(),
                        progress={"rounds": completed}, order=completed, usage_range=position,
                        score=score, metric=metric, reuse_identical=True)

        def validated_checkpoint():
            nonlocal score, metric, validation_status
            if "validation" in components and validation_status != "reached":
                # A scheduled score can select the best checkpoint even without an early-stop target.
                validation_status = "pending"
            if context.stop_requested():
                raise Interrupted("XOR training stopped at a round boundary")
            score, metric = self._validate(components, context, model, completed)
            if validation_status == "pending":
                reached = self.target_score is not None and score is not None and (
                    score <= self.target_score if self.minimize else score >= self.target_score
                )
                validation_status = "reached" if reached else None
            return context.save_checkpoint(**snapshot())

        context.log("dataset_split", component="dataset", version=version, split="train")
        context.start_training(model_state=model.state_dict(), training_state=training_state(),
                               progress={"rounds": completed})
        updating_round = False
        try:
            if validation_status == "pending":
                latest = validated_checkpoint()
            while completed < self.rounds and validation_status != "reached":
                if context.stop_requested():
                    raise Interrupted("XOR training stopped at a round boundary")
                updating_round = True
                position, loss = self._train_round(context, model, transform, version, features, labels,
                                                   ids, rng, completed + 1, position)
                updating_round = False
                completed += 1
                score = metric = None
                if completed % self.save_every == 0 or completed == self.rounds:
                    context.log("training_progress", rounds=completed, loss=loss)
                    latest = validated_checkpoint()
            if latest is None:  # A completed training run can also be resumed.
                latest = validated_checkpoint()
        except Interrupted:
            if not updating_round:
                with optional_stop_checkpoint(context, usage_range=position, rounds=completed):
                    context.save_checkpoint(**snapshot())
            raise

        selected = latest
        if self.final_checkpoint == "best":
            best = context.best_checkpoint(direction="min" if self.minimize else "max")
            selected = best[0] if best else None
        reason = "target_score_reached" if validation_status == "reached" else "round_limit"
        result = {"checkpoint": selected, "required_checkpoint": latest,
                  "selection": self.final_checkpoint, "rounds": completed,
                  "usage_range": position, "reason": reason}
        if selected is None:
            result.update(evaluation_disposition="skipped", evaluation_reason="no complete validation result")
        return result


class MiniBatch(FullBatch):
    def __init__(self, rounds: int = 20, rate: float = 0.35, save_every: int = 5, seed: int = 17,
                 batch_size: int = 32, selection_metric: str = "accuracy", minimize: bool = False,
                 final_checkpoint: str = "latest", target_score: float | None = None):
        super().__init__(rounds, rate, save_every, seed, selection_metric, minimize, final_checkpoint, target_score)
        self.batch_size = batch_size

    def batches(self, size: int, rng):
        order = rng.permutation(size)
        for offset in range(0, size, self.batch_size):
            yield order[offset:offset + self.batch_size]
