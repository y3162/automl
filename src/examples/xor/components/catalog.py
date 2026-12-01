"""XOR recipe validation and regeneration criteria."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from automl.dataset.catalog import CatalogDataset as FixedCatalog
from automl.dataset.catalog import check_digest, check_json_reference, json_bytes, matches_json, store_path
from automl.transform import Identity, Transform, replay_stages, validate_stages


def _recipe_input(recipe):
    if "stages" not in recipe:
        return recipe.get("input")
    if {"input", "transform", "transform_version", "conditions"} & recipe.keys():
        raise ValueError("Transform stages already identify the XOR recipe input and conditions")
    stages = recipe["stages"]
    validate_stages(stages, require_reference=True)
    if not stages:
        raise ValueError("XOR recipe needs a Transform stage")
    original = stages[0]["input"]
    if set(original) != {"dataset_version", "sample_id"}:
        raise ValueError("XOR recipe needs an original Dataset version and sample")
    for stage in stages[1:]:
        if "stage" not in stage["input"] and stage["input"] != original:
            raise ValueError("XOR recipe stages must use the same original sample")
    return [original["dataset_version"], original["sample_id"]]


def _require_training_recipe(recipe):
    if isinstance(recipe, dict):
        if "stages" in recipe:
            _recipe_input(recipe)
            return
        if (recipe.get("input") and isinstance(recipe.get("transform"), str) and recipe["transform"]
                and isinstance(recipe.get("transform_version"), str) and recipe["transform_version"]
                and isinstance(recipe.get("conditions"), dict)):
            return
    raise ValueError("Training requires a replayable recipe with recorded Transform stages")


def _replay_stages(request):
    from automl.experiment.config import Components

    def resolve(reference):
        name = reference["name"]
        specs = {name: {key: reference[key] for key in ("implementation", "settings")}}
        return Components({"components": specs}, request["root"], source_id=request["source_id"]).create(name, Transform)

    return replay_stages(request["stages"], get_input=lambda _: request["data"], resolve=resolve)[-1]


def _replay_frozen_recipe(store, root, stages, data, trees):
    from automl.experiment import replay

    sources = {s["component"]["source_id"] for s in stages}
    if len(sources) != 1:
        raise ValueError("XOR recipe stages require one frozen project source")
    source_id, = sources
    if source_id not in trees:
        trees[source_id] = replay.restore_source(store, source_id)
    tree = trees[source_id]
    request = {"source_id": source_id, "root": str(root), "stages": stages, "data": data}
    if Path(__file__).resolve().is_relative_to(tree):
        return _replay_stages(request)
    script = """
import json
import sys
from contextlib import redirect_stdout
from examples.xor.components.catalog import _replay_stages, json_bytes

with redirect_stdout(sys.stderr):
    data = _replay_stages(json.load(sys.stdin))
sys.stdout.buffer.write(json_bytes(data))
"""
    result = subprocess.run([sys.executable, "-S", "-P", "-c", script], cwd=tree,
                            env=replay.process_environment(tree, root=store), input=json_bytes(request),
                            capture_output=True)
    if result.returncode:
        raise ValueError(f"Could not replay frozen XOR Transform stages: {result.stderr.decode(errors='replace')[-2000:]}")
    return json.loads(result.stdout)


def _check_xor_registration(recipe, content, get_input, *, store, root, trees):
    if recipe is None:
        check_json_reference(recipe, content)
        return
    if not isinstance(recipe, dict):
        raise ValueError("an XOR recipe must be a mapping")
    sample = None
    ref = _recipe_input(recipe)
    if ref is not None or "input" in recipe:
        if not isinstance(ref, (list, tuple)) or len(ref) != 2 or not all(isinstance(i, str) for i in ref):
            raise ValueError("recipe input must contain [version_id, sample_id]")
        try:
            sample = get_input(*ref)
        except (KeyError, FileNotFoundError) as exc:
            raise ValueError(f"recipe input unavailable: {ref}") from exc
    check_json_reference(recipe, content)
    if "stages" in recipe:
        if type(recipe.get("batched", False)) is not bool:
            raise ValueError("XOR transform replay requires a boolean batched flag")
        inputs = [sample.data] if recipe.get("batched", False) else sample.data
        regenerated = _replay_frozen_recipe(store, root, recipe["stages"], inputs, trees)
        if content is not None and json_bytes(regenerated) != json_bytes(content):
            raise ValueError("generated content differs from the XOR recipe")
        check_json_reference(recipe, regenerated)
        return
    # Cross-check replayable recipes against their stated input even when the
    # provided content's digest is itself correct.
    from .data import ScaleFeatures

    transform_name = recipe.get("transform")
    settings = recipe.get("conditions")
    implementations = {
        "automl.transform.Identity": Identity,
        "examples.xor.components.data.ScaleFeatures": ScaleFeatures,
    }
    if transform_name not in implementations or recipe.get("transform_version") != "1":
        if "expected_sha256" not in recipe:
            raise ValueError("XOR content needs a replayable transform recipe or expected_sha256")
        return
    if sample is None or not isinstance(settings, dict) or type(recipe.get("batched", False)) is not bool:
        raise ValueError("XOR transform replay requires an input, conditions and a boolean batched flag")
    implementation = implementations[transform_name]
    # These two local transforms have no external inputs or project settings.
    transform = implementation(**implementation.resolve_settings(settings, Path()))
    inputs = [sample.data] if recipe.get("batched", False) else sample.data
    regenerated = transform.apply(inputs, reproduction=settings).data
    if content is not None and json_bytes(regenerated) != json_bytes(content):
        raise ValueError("generated content differs from the XOR recipe")
    check_json_reference(recipe, regenerated)


class CatalogDataset(FixedCatalog):
    def _check_recipe(self, recipe: dict, content: Any, *, accepted=False) -> None:
        if (not accepted and isinstance(recipe, dict) and "stages" not in recipe
                and {"transform", "transform_version"} & recipe.keys()):
            raise ValueError("New XOR Transform recipes require stages from a resolved component")
        _check_xor_registration(recipe, content, lambda version, sample: self.open_version(version).get_sample(sample),
                                store=self.store, root=self.root, trees={})

    def ensure_recipe(self, sample_id: str, *, recipe: dict | None = None) -> dict:
        """Require a fixed input and recorded stage conditions for training.

        A content-only registration can supply its recipe on first use. Further uses
        read the same recipe, and retrying the original registration keeps its ID.
        """
        with self._generated_update(sample_id) as (db, registration, saved):
            stored = saved["recipe"]
            if stored is not None:
                if recipe is not None and json_bytes(recipe) != registration.recipe:
                    raise ValueError(f"generated sample {sample_id} already has a different recipe")
                recipe = stored
            _require_training_recipe(recipe)
            self._check_recipe(recipe, saved["content"], accepted=stored is not None)
            if stored is None:
                encoded = json_bytes(recipe)
                db.execute("UPDATE generated SET recipe=? WHERE id=?", (encoded, sample_id))
                self._record_registration(db, registration.request, sample_id, registration.payload, encoded)
                self._audit_changes(db)
            return recipe

    def verify_generated(self, sample_id: str, regenerated: Any) -> bool:
        return matches_json(self.get_generated(sample_id), regenerated)


def audit_recipes(store, db, get_input):
    trees = {}
    for request, payload, recipe in db.execute("SELECT request,registration,recipe FROM generated WHERE id IS NOT NULL"):
        try:
            _check_xor_registration(json.loads(recipe), json.loads(payload)["content"], get_input,
                                    store=store, root=store, trees=trees)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid XOR registration {request}: {exc}") from exc
