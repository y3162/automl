"""XOR recipe validation and regeneration criteria."""

import hashlib
import json
from typing import Any

from automl.dataset.catalog import CatalogDataset as FixedCatalog
from automl.dataset.catalog import check_digest, connect, json_bytes, matches_json, store_path


class CatalogDataset(FixedCatalog):
    def _check_recipe(self, recipe: dict, content: Any) -> None:
        if not isinstance(recipe, dict):
            raise ValueError("an XOR recipe must be a mapping")
        if "input" in recipe:
            ref = recipe["input"]
            if not isinstance(ref, (list, tuple)) or len(ref) != 2 or not all(isinstance(i, str) for i in ref):
                raise ValueError("recipe input must contain [version_id, sample_id]")
            try:
                self.open_version(ref[0]).get_sample(ref[1])
            except (KeyError, FileNotFoundError) as exc:
                raise ValueError(f"recipe input unavailable: {ref}") from exc
        if "expected_sha256" in recipe:
            digest = recipe["expected_sha256"]
            check_digest(digest)
            if content is not None and hashlib.sha256(json_bytes(content)).hexdigest() != digest:
                raise ValueError("generated content differs from recipe expected_sha256")

    def ensure_recipe(self, sample_id: str, *, recipe: dict | None = None) -> dict:
        """Require a versioned input, transform version and applied conditions for training.

        A content-only registration can supply its recipe on first use. Further uses
        read the same recipe, and retrying the original registration keeps its ID.
        """
        with connect(self.catalog) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT registration, recipe FROM generated WHERE id=?", (sample_id,)).fetchone()
            if row is None:
                raise KeyError(sample_id)
            stored = json.loads(row[1])
            if stored is not None:
                if recipe is not None and json_bytes(recipe) != row[1]:
                    raise ValueError(f"generated sample {sample_id} already has a different recipe")
                recipe = stored
            if (not isinstance(recipe, dict) or not recipe.get("input")
                    or not isinstance(recipe.get("transform"), str) or not recipe["transform"]
                    or not isinstance(recipe.get("transform_version"), str) or not recipe["transform_version"]
                    or not isinstance(recipe.get("conditions"), dict)):
                raise ValueError("training requires a recipe with input, transform, transform_version and conditions")
            self._check_recipe(recipe, json.loads(row[0])["content"])
            if stored is None:
                db.execute("UPDATE generated SET recipe=? WHERE id=?", (json_bytes(recipe), sample_id))
                request, = db.execute("SELECT request FROM generated WHERE id=?", (sample_id,)).fetchone()
                self._record_registration(db, request, sample_id, row[0], json_bytes(recipe))
            return recipe

    def verify_generated(self, sample_id: str, regenerated: Any) -> bool:
        return matches_json(self.get_generated(sample_id), regenerated)


def audit_recipes(db, versions):
    for request, payload, recipe in db.execute("SELECT request,registration,recipe FROM generated WHERE id IS NOT NULL"):
        recipe = json.loads(recipe)
        if recipe is None:
            continue
        if not isinstance(recipe, dict):
            raise ValueError(f"Invalid XOR recipe: {request}")
        if "input" in recipe:
            version, sample = recipe["input"]
            if sample not in versions[version]:
                raise ValueError(f"Missing XOR recipe input: {request}")
        if "expected_sha256" in recipe:
            digest = recipe["expected_sha256"]
            check_digest(digest)
            content = json.loads(payload)["content"]
            if content is not None and hashlib.sha256(json_bytes(content)).hexdigest() != digest:
                raise ValueError(f"Recipe checksum mismatch: {request}")
