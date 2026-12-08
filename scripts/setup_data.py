"""Prepare corpora configured in the project .env via make setup-data."""

import os
from pathlib import Path

from corpora.catalog import CATALOG
from corpora.index import setup_audio
from examples.mnist.prepare import CORPUS_PATH, IDX_ENV, setup_data as setup_mnist


def configured_sources(project, env):
    variables = {name: variable for name, (variable, _) in CATALOG.items()}
    selected = env.get("CORPUS")
    if selected and selected != "mnist":
        if selected not in variables:
            raise ValueError(f"Unknown corpus ID {selected!r}. Available: mnist, {', '.join(variables)}")
        variable = variables[selected]
        if not env.get(variable):
            raise ValueError(f"Set {variable} in .env for {selected}")
        return {selected: project / Path(env[variable]).expanduser()}
    known = set(variables.values()) | set(IDX_ENV.values())
    prefixes = ("MNIST_",) if selected == "mnist" else ("MNIST_", "CORPUS_")
    unknown = sorted(key for key, value in env.items() if value and key.startswith(prefixes) and key not in known)
    if unknown:
        raise ValueError(f"Unknown corpus variables in .env: {', '.join(unknown)}. See .env.example.")
    sources = {}
    if not selected:
        sources = {name: project / Path(env[key]).expanduser() for name, key in variables.items() if env.get(key)}
    if selected == "mnist" or any(env.get(key) for key in IDX_ENV.values()):
        missing = [key for key in IDX_ENV.values() if not env.get(key)]
        if missing:
            raise ValueError(f"Set all four MNIST IDX paths in .env. Missing: {', '.join(missing)}")
        sources["mnist"] = {role: project / Path(env[key]).expanduser() for role, key in IDX_ENV.items()}
    if not sources:
        raise ValueError("Set the four MNIST IDX paths or a CORPUS_* path in .env")
    return sources


def main():
    project = Path(__file__).resolve().parents[1]
    sources = configured_sources(project, os.environ)
    try:
        jobs = int(os.environ.get("JOBS", "4"))
    except ValueError:
        raise ValueError("JOBS must be a positive integer") from None
    if jobs < 1:
        raise ValueError("JOBS must be a positive integer")

    failures = []
    mnist = sources.pop("mnist", None)
    if mnist is not None:
        try:
            counts = setup_mnist(project, mnist)
        except (OSError, ValueError) as exc:
            failures.append(f"mnist: {exc}")
        else:
            print(f"{CORPUS_PATH}: {counts['train']} training and {counts['test']} test images")
    try:
        setup_audio(project, sources, jobs)
    except (OSError, RuntimeError) as exc:
        failures.append(str(exc))
    if failures:
        raise RuntimeError("\n".join(failures))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
