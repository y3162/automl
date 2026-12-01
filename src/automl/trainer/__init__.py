"""Training interface for methods selected by experiment configuration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from copy import deepcopy
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from automl.contracts import Component, State
from automl.transform import Transform

if TYPE_CHECKING:
    from automl.experiment import Components, RunContext


@contextmanager
def optional_stop_checkpoint(context, *, usage_range, **progress):
    """Check the stop boundary, then attempt the optional snapshot and its publication."""
    from automl.experiment.errors import TrainingUsageError

    context.verify_usage(usage_range)
    try:
        yield
    except TrainingUsageError:
        # Usage integrity is required whether or not a new checkpoint is retained.
        raise
    except Exception as exc:
        context.log("interruption_checkpoint_failed", **progress, reason=str(exc) or type(exc).__name__)


class Trainer(Component, ABC):
    supports_resume: ClassVar[bool] = False
    continuation_transforms: ClassVar[tuple[str, ...]] = ()

    @staticmethod
    def rank_checkpoint_candidates(lineage, *, direction, metric):
        """Rank scored checkpoints on the exact continuation path by default.

        Each segment supplies all checkpoints in publication order and the
        concrete boundary from which its successor continued. Trainers may
        define a different candidate scope or ranking for their task.
        """
        if direction not in ('min', 'max'):
            raise ValueError('checkpoint score direction must be min or max')
        ranked = []
        for segment in reversed(lineage):
            if not segment['on_resume_path']:
                continue
            candidates = segment['checkpoints']
            boundary = segment['boundary']
            if boundary:
                if boundary['kind'] == 'start_state':
                    continue
                cut = next(i for i, point in enumerate(candidates) if point['id'] == boundary['id'])
                order = boundary['order']
                candidates = [point for i, point in enumerate(candidates)
                              if point['order'] < order or (point['order'] == order and i <= cut)]
            for point in candidates:
                recorded = point['details'].get('metric')
                if isinstance(recorded, dict):
                    recorded = recorded.get('name')
                if (point['checkpoint_state'] == 'retained' and point['details'].get('score') is not None
                        and (metric is None or metric == recorded)):
                    ranked.append(point)
        return sorted(ranked, key=lambda point: point['details']['score'], reverse=direction == 'max')

    @classmethod
    def validate_components(cls, implementations):
        for name in cls.continuation_transforms:
            if name in implementations:
                transform = implementations[name]
                if not issubclass(transform, Transform):
                    raise ValueError(f"{name} must implement Transform for continuation")
                transform.require_continuation()

    def validate_resume(self, training_state: State, progress: dict[str, Any]) -> None:
        """Check the task-specific resume contract before admitting a new run."""
        if not self.supports_resume:
            raise ValueError(f"{type(self).__name__} does not support resuming training")

    def validate_restored_checkpoint(self, models, training_state: State, progress: dict[str, Any]) -> None:
        """Check the full resume input with the named Models privately restored.

        Override when validation of the continuation state needs the matching
        Models, for example to verify optimizer state against the parameters.
        """
        self.validate_resume(training_state, progress)

    @staticmethod
    def checkpoint_transform_states(training_state, **transforms):
        """Include JSON-compatible state from live training Transforms in a mapping checkpoint."""
        states = {}
        for name, transform in transforms.items():
            if transform is not None and transform.stateful:
                transform.require_continuation()
                states[name] = deepcopy(transform.export_state())
        if states:
            training_state = {**training_state, "transform_states": states}
        return training_state

    @staticmethod
    def restore_transform_states(training_state, **transforms):
        """Restore future choices before applying any stage in the continued run."""
        stateful = {name: transform for name, transform in transforms.items()
                    if transform is not None and transform.stateful}
        states = training_state.get("transform_states", {})
        if not isinstance(states, dict) or states.keys() != stateful.keys():
            raise ValueError("Checkpoint does not match the stateful training Transforms")
        for name, transform in stateful.items():
            transform.require_continuation()
            transform.import_state(deepcopy(states[name]))

    def validate_transform_resume(self, components, training_state):
        """Check whether declared training Transforms accept the retained state."""
        if self.continuation_transforms:
            transforms = {name: components.create(name, Transform) for name in self.continuation_transforms
                          if name in components}
            self.restore_transform_states(training_state, **transforms)

    def validate_checkpoint(self, training_state: State, progress: dict[str, Any]) -> None:
        """Raise if this state is unsuitable for publication as a checkpoint.

        A resumable Trainer accepts state that meets its resume contract.
        Trainers can also impose requirements for snapshots used in other ways.
        """
        if self.supports_resume:
            self.validate_resume(training_state, progress)

    @abstractmethod
    def train(
        self,
        components: Components,
        context: RunContext,
        *,
        start_method: Literal["new", "resume"],
    ) -> dict[str, Any]:
        """Train and report the outcome, including any checkpoint for evaluation.

        Record the initialized (or fully restored) state with
        `context.start_training` before the first update. Report the actual
        data used and poll for stop requests at safe points. Join or wait for
        all necessary participants' durable usage writes before returning
        success. Return `usage_range` with the last used position per process
        (or an integer for a single process). Include `checkpoint` when
        selecting a saved model for post-training evaluation. Set
        `required_checkpoint` to the concrete point whose publication is a
        condition of training success. Trainers that
        promise replayable decisions must retain their received and applied
        evaluation state in the continuation state.
        """
