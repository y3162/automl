"""Model construction and checkpoint state shared by all tasks."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, Self

from automl.contracts import Component, State


class Model(Component, ABC):
    initialization_report: dict[str, list[str]] | None = None
    _construction: dict[str, Any] | None = None

    @classmethod
    def build(
        cls,
        settings: dict[str, Any],
        *,
        root: Path,
        mode: Literal["new", "restore", "initialize"],
        state: State | None = None,
        retain: Sequence[str] | None = None,
    ) -> Self:
        """Build a fresh model, restore a checkpoint, or initialize a new branch.

        The model stays private until all requested state has been loaded.
        """
        if mode not in {"new", "restore", "initialize"}:
            raise ValueError(f"unknown model construction mode: {mode!r}")
        if (state is None) != (mode == "new"):
            raise ValueError(f"mode {mode!r} requires " + ("no checkpoint" if mode == "new" else "a checkpoint"))
        if retain is not None:
            if mode != "initialize":
                raise ValueError("retain is only valid for initialization from a checkpoint")
            if isinstance(retain, (str, bytes)) or not isinstance(retain, Sequence):
                raise ValueError("retain must be a sequence of state names")
            if any(not isinstance(name, str) or not name for name in retain):
                raise ValueError("each retain entry must be a nonempty state name")

        resolved = cls.resolve_settings(deepcopy(settings), root)
        model = super().build(deepcopy(resolved), root=root)
        model._construction = {"implementation": f"{cls.__module__}.{cls.__qualname__}",
                               "settings": deepcopy(resolved)}
        if mode == "restore":
            model.load_state_dict(state)
        elif mode == "initialize":
            model.initialization_report = model.initialize_from(state, retain)
        return model

    def _bind_model_implementation(self, implementation: str) -> None:
        if self._construction is not None:
            self._construction["implementation"] = implementation

    def model_definition(self) -> dict[str, Any] | None:
        """Describe how to rebuild this model, including its effective settings.

        Custom construction can provide an equivalent importable definition.
        ``None`` means the definition is unknown.
        """
        return deepcopy(self._construction)

    def model_identity(self) -> dict[str, Any] | None:
        """Return the JSON identity of this model's computation apart from its state.

        The default is the resolved construction definition. A model with
        additional effective conditions must include them in its identity or
        report identity as unknown. The identity must be stable across exact retries.
        """
        return self.model_definition()

    def state_fingerprint(self, state: State) -> str:
        """Identify the semantic state of a snapshot for a request comparison.

        Exact serialized content is the default. Models whose representation
        contains incidental differences can supply their own stable fingerprint.
        """
        if isinstance(state, bytes):
            return "bytes:" + hashlib.sha256(state).hexdigest()
        if not isinstance(state, dict):
            raise ValueError("Model state must be a dictionary or bytes")
        encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode("utf-8")
        return "json:" + hashlib.sha256(encoded).hexdigest()

    @classmethod
    def validate_checkpoint(cls, state: State, *, settings: dict[str, Any], root: Path) -> Self | None:
        """Raise if the exact saved state is unusable under these settings.

        The default exercises a private restore. A Model can implement the same
        semantic checks without allocating a second live model. Return a
        restored model when available for a Trainer's joint validation.
        """
        return cls.build(settings, root=root, mode="restore", state=state)

    @abstractmethod
    def state_dict(self) -> State:
        """Capture the complete model state, including learned non-parameter state."""

    @abstractmethod
    def load_state_dict(self, state: State) -> None:
        """Restore the complete state or raise with the missing or incompatible part."""

    def initialize_from(
        self, state: State, retain: Sequence[str] | None = None,
    ) -> dict[str, list[str]]:
        """Default to full inheritance. Implementations define partial-state names."""
        if retain is not None:
            raise ValueError(f"{type(self).__name__} cannot selectively retain {list(retain)!r}")
        self.load_state_dict(state)
        names = sorted(state) if isinstance(state, dict) else ["model"]
        return {"retained": names, "initialized": []}
