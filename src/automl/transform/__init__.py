"""Transform one or more supplied values independently of their storage."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, ClassVar

from automl.contracts import Component


_COMPONENT_REFERENCE_FIELDS = {"name", "implementation", "settings", "source_id", "reproduction_schema"}


@dataclass(frozen=True)
class TransformResult:
    """Output and the conditions to use when replaying this stage."""

    data: Any
    reproduction: Any


class Transform(Component, ABC):
    stateful: ClassVar[bool] = False
    reproduction_schema: ClassVar[str | None] = None

    @abstractmethod
    def apply(self, data: Any, *, reproduction: Any = None) -> TransformResult:
        """Apply this stage, replaying the recorded choices when supplied."""

    def export_state(self) -> Any:
        """Capture the state needed to make the next choices during continuation."""
        raise NotImplementedError("Stateful Transform must implement export_state")

    def import_state(self, state: Any) -> None:
        """Validate and restore state captured at a training checkpoint."""
        raise NotImplementedError("Stateful Transform must implement import_state")

    @classmethod
    def require_continuation(cls) -> None:
        if cls.stateful and (cls.export_state is Transform.export_state
                             or cls.import_state is Transform.import_state):
            raise ValueError(f"{cls.__name__} does not support stateful Transform continuation")

    def _bind_component_reference(self, name, definition, source_id):
        self._automl_reference = {
            "name": name, **deepcopy(definition), "source_id": source_id,
            "reproduction_schema": self.reproduction_schema,
        }

    def component_reference(self) -> dict | None:
        """Identify the resolved construction in frozen source, if known."""
        return deepcopy(getattr(self, "_automl_reference", None))

    def apply_stage(self, data: Any, *, input: Mapping, applied: bool = True) -> tuple[Any, dict]:
        """Return a stage record alongside the output of the same occurrence."""
        if not isinstance(input, Mapping) or not input:
            raise ValueError("Transform stage requires an input reference")
        if type(applied) is not bool:
            raise ValueError("Transform stage applied must be a boolean")
        result = self.apply(data) if applied else TransformResult(data, None)
        return result.data, {"component": self.component_reference(), "input": deepcopy(dict(input)),
                             "applied": applied, "reproduction": deepcopy(result.reproduction)}


def validate_stages(stages, *, require_reference=False):
    """Check ordered stage records and references to earlier stage outputs."""
    if not isinstance(stages, (list, tuple)):
        raise ValueError("Transform stages must be an ordered sequence")
    for index, stage in enumerate(stages):
        if (not isinstance(stage, Mapping) or set(stage) != {"component", "input", "applied", "reproduction"}
                or not isinstance(stage["input"], Mapping) or not stage["input"]
                or type(stage["applied"]) is not bool
                or not stage["applied"] and stage["reproduction"] is not None):
            raise ValueError(f"Invalid Transform stage {index}")
        if "stage" in stage["input"]:
            parent = stage["input"]["stage"]
            if type(parent) is not int or not 0 <= parent < index:
                raise ValueError(f"Transform stage {index} must refer to an earlier stage")
        reference = stage["component"]
        if reference is None:
            if require_reference:
                raise ValueError(f"Unknown Transform component reference at stage {index}")
            continue
        try:
            _validate_component_reference(reference)
        except ValueError as exc:
            raise ValueError(f"{exc} at stage {index}") from exc


def _validate_component_reference(reference):
    if (not isinstance(reference, Mapping) or reference.keys() != _COMPONENT_REFERENCE_FIELDS
            or not all(isinstance(reference[key], str) and reference[key]
                       for key in ("name", "implementation", "source_id"))
            or len(reference["source_id"]) != 64
            or any(char not in "0123456789abcdef" for char in reference["source_id"])
            or not isinstance(reference["settings"], Mapping)
            or (reference["reproduction_schema"] is not None
                and not isinstance(reference["reproduction_schema"], str))):
        raise ValueError("Invalid Transform component reference")


def component_references(value):
    """Find explicitly structured component references in JSON values."""
    if isinstance(value, Mapping):
        if value.keys() == _COMPONENT_REFERENCE_FIELDS:
            _validate_component_reference(value)
            yield value
        for child in value.values():
            yield from component_references(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from component_references(child)


def replay_stages(stages, *, get_input, resolve):
    """Replay ordered stages using caller-resolved original inputs and frozen components."""
    validate_stages(stages, require_reference=True)
    outputs = []
    for stage in stages:
        source = stage["input"]
        data = outputs[source["stage"]] if "stage" in source else get_input(source)
        if stage["applied"]:
            transform = resolve(stage["component"])
            if transform.component_reference() != stage["component"]:
                raise ValueError("Resolved Transform differs from the recorded component reference")
            result = transform.apply(data, reproduction=deepcopy(stage["reproduction"]))
            applied = json.dumps(result.reproduction, sort_keys=True, allow_nan=False)
            recorded = json.dumps(stage["reproduction"], sort_keys=True, allow_nan=False)
            if applied != recorded:
                raise ValueError("Replayed Transform conditions differ from the recorded stage")
            data = result.data
        outputs.append(data)
    return outputs


class Identity(Transform):
    """Pass through both payload and annotations. No execution choices are made."""

    def apply(self, data: Any, *, reproduction: Any = None) -> TransformResult:
        if reproduction is not None and reproduction != {}:
            raise ValueError("Identity expects an empty reproduction mapping")
        return TransformResult(data=data, reproduction={})
