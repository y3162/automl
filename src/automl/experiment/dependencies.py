"""Read and compare dependency versions inside the interpreter doing the work."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
import sys
from collections.abc import Mapping
from contextlib import redirect_stdout


def environment(packages=()) -> dict[str, str | None]:
    versions = {"python": platform.python_version(), "implementation": platform.python_implementation()}
    for package in sorted((set(packages) | {"numpy", "PyYAML"}) - versions.keys()):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def compare_environment(recorded, current, config):
    """Ask Components which of their declared dependency differences they reject."""
    changed = {name for name in recorded if current.get(name) is None or recorded[name] != current[name]}
    if not changed:
        return []

    def issue(dependency, reason, *, component=None, severity="error"):
        result = {"item": dependency, "dependency": dependency, "reason": reason,
                  "recorded": recorded[dependency], "current": current.get(dependency)}
        if severity == "warning":
            result["severity"] = severity
        if component is not None:
            result["component"] = component
        return result

    issues = []
    rejected = set()
    for name, spec in config.get("components", {}).items():
        plan = config.get("plan", ())
        if name == "trainer" and "train" not in plan:
            continue
        try:
            module, _, attr = spec["implementation"].rpartition(".")
            component = getattr(importlib.import_module(module), attr)
            check = getattr(component, "dependency_incompatibilities", None)
            if check is None:
                continue
            declared = set(component.dependencies(name, config["components"], plan))
            if not declared & changed:
                continue
            reasons = check(name, config["components"], plan, dict(recorded), dict(current))
            if not isinstance(reasons, Mapping) or any(
                dep not in declared & changed or not isinstance(reason, str) or not reason.strip()
                for dep, reason in reasons.items()
            ):
                raise ValueError("Expected reasons for changed, declared dependencies")
            for dep, reason in reasons.items():
                issues.append(issue(dep, reason, component=name))
                rejected.add(dep)
        except Exception as exc:
            issues.append({"item": "execution", "component": name,
                           "reason": f"Cannot check dependency compatibility: {exc}"})
    for name in sorted(changed - rejected):
        if current.get(name) is None:
            issues.append(issue(name, "Required dependency is missing", component="runtime"))
        else:
            issues.append(issue(name, "Dependency environment differs", severity="warning"))
    return issues


if __name__ == "__main__":
    request = json.load(sys.stdin)
    saved = request["recorded"]
    with redirect_stdout(sys.stderr):
        issues = compare_environment(saved, environment(saved), request["config"])
    print(json.dumps(issues, allow_nan=False))
