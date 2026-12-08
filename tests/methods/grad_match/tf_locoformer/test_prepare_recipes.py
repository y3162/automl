from hashlib import sha256
import json
from random import Random

import pytest

from automl.experiment.state import json_bytes
from methods.grad_match.tf_locoformer.v1._dns_recipes import DNSRecipes
from methods.grad_match.tf_locoformer.v1._dns_snapshot import DNS_KAISER_RENDERER, DNS_SHARED_RETRY_POLICY
from methods.grad_match.tf_locoformer.v1.prepare_recipes import freeze_recipes


def test_freeze_all_validation_and_fixed_subset(dns_fixture, recipe_manifest, tmp_path):
    snapshot, _, _ = dns_fixture
    source_catalog = recipe_manifest.with_name("sources.json")
    templates = (snapshot / "docs.jsonl").read_bytes().splitlines()
    by_utterance, candidates = {}, []
    for index in reversed(range(30)):
        recipe = json.loads(templates[index % len(templates)])["doc_json"]
        utterance = f"reader_1_fileid_{index}"
        recipe["algorithm_version"] = 2
        recipe["draws"].update(utt_id=utterance, renderer=DNS_KAISER_RENDERER,
                               retry_policy=DNS_SHARED_RETRY_POLICY)
        case_id = sha256(json_bytes(recipe)).hexdigest()
        by_utterance[utterance] = case_id
        candidates.append({"case_id": case_id, "doc_json": recipe})

    candidate_path = tmp_path / "accepted.jsonl"
    payload = b"\n".join(map(json_bytes, candidates)) + b"\n"
    candidate_path.write_bytes(payload)
    generation = {
        "renderer": DNS_KAISER_RENDERER,
        "count": len(candidates),
        "accepted_sha256": sha256(payload).hexdigest(),
        "sources_sha256": sha256(source_catalog.read_bytes()).hexdigest(),
    }
    generation_path = tmp_path / "generation.json"
    generation_path.write_bytes(json_bytes(generation))
    output = tmp_path / "frozen"
    freeze_recipes(candidate_path, source_catalog, output, expected_cases=30, valid_count=1)
    repeated = tmp_path / "repeated"
    freeze_recipes(candidate_path, source_catalog, repeated, expected_cases=30, valid_count=1)
    for path in output.rglob("*.json"):
        assert path.read_bytes() == (repeated / path.relative_to(output)).read_bytes()

    manifest = output / "manifest.json"
    subset_manifest = output / "manifest_subset.json"
    full = DNSRecipes(manifest, train_limit=None, valid_limit=None)
    subset = DNSRecipes(subset_manifest, train_limit=None, valid_limit=None)
    assert full.name == "tf_locoformer.dns.accept_recipe.full_valid"
    assert subset.name == "tf_locoformer.dns.accept_recipe.subset_valid"
    expected = tuple(by_utterance[key] for key in sorted(by_utterance))
    assert full.splits == {"train": expected[:27], "valid": expected[27:]}
    assert subset.splits == {"train": full.splits["train"],
                             "valid": tuple(Random(20261209).sample(full.splits["valid"], 1))}
    case_id, = subset.splits["valid"]
    assert subset.mix(case_id) == full.mix(case_id)
    assert full.renderer == subset.renderer == DNS_KAISER_RENDERER
    assert full.snapshot_hash != subset.snapshot_hash
    assert json.loads(manifest.read_bytes())["generation"] == generation
    assert json.loads(subset_manifest.read_bytes())["selection"]["subset"]["parent_manifest_sha256"] == (
        full.snapshot_hash
    )
    assert json.loads(manifest.read_bytes())["splits"]["train"] == (
        json.loads(subset_manifest.read_bytes())["splits"]["train"]
    )

    candidate_path.write_bytes(payload.replace(b"\n", b" \n", 1))
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="generation metadata does not match"):
        freeze_recipes(candidate_path, source_catalog, rejected, expected_cases=30, valid_count=1)
    assert not rejected.exists()
