"""Freeze DNS training and validation recipes from accepted candidates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from ._dns_recipes import FORMAT, _sources
from ._dns_snapshot import ALGORITHM, DNS_KAISER_RENDERER, RENDERER, SAMPLE_RATE, _digest, legacy_mix


_SEED = 20261107
_SUBSET_SEED = 20261209
_SHARD_SIZE = 16384


def _split(stream, expected_cases, renderer):
    # Keep only identifiers and offsets while sorting the complete population.
    by_utterance = {}
    case_ids = set()
    test_ids = set()
    digest = sha256()
    offset = 0
    for line in stream:
        digest.update(line)
        position, offset = offset, offset + len(line)
        row = json.loads(line)
        case_id, recipe = row["case_id"], row["doc_json"]
        if recipe.get("recipe_version") == 1 and recipe["sources"].keys() == {"clean", "noisy"}:
            test_ids.add(case_id)
            continue  # Recorded DNS test pairs have their own split.
        if (recipe.get("algorithm") != ALGORITHM or recipe["draws"]["renderer"] != renderer
                or _digest(recipe) != case_id):
            raise ValueError(f"Invalid accepted DNS recipe {case_id}")
        if case_id in case_ids:
            raise ValueError(f"Repeated accepted DNS recipe {case_id}")
        case_ids.add(case_id)
        utt_id = recipe["draws"]["utt_id"]
        if not isinstance(utt_id, str) or not utt_id or utt_id in by_utterance:
            raise ValueError(f"Invalid or repeated DNS utterance ID: {utt_id!r}")
        by_utterance[utt_id] = (case_id, position)
    if len(by_utterance) != expected_cases:
        raise ValueError(f"Expected {expected_cases} accepted DNS cases, found {len(by_utterance)}")
    # ESPnet sorts utterance IDs with LC_ALL=C before taking the first 90%.
    ordered = [by_utterance[key] for key in sorted(by_utterance)]
    if case_ids & test_ids:
        raise ValueError("A DNS training or validation candidate also occurs in the test set")
    boundary = len(ordered) * 9 // 10
    if not boundary or boundary == len(ordered):
        raise ValueError("DNS candidates must support nonempty training and validation splits")
    return {"train": ordered[:boundary], "valid": ordered[boundary:]}, digest.hexdigest()


def _subset(pool, valid_count, seed, renderer):
    if type(valid_count) is not int or not 1 <= valid_count <= len(pool):
        raise ValueError(f"Cannot select {valid_count} validation cases from a pool of {len(pool)}")
    if renderer == DNS_KAISER_RENDERER:
        # Sample once without replacement and keep the selected cases in validation order.
        positions = Random(seed).sample(range(len(pool)), valid_count)
        return [pool[index] for index in sorted(positions)]

    def rank(entry):
        case_id, _ = entry
        return sha256(f"{seed}\n{case_id}".encode("ascii")).digest(), case_id

    return sorted(sorted(pool, key=rank)[:valid_count])


def _recipe(stream, case_id, position):
    stream.seek(position)
    row = json.loads(stream.readline())
    if row["case_id"] != case_id or _digest(row["doc_json"]) != case_id:
        raise ValueError(f"DNS candidate changed during preparation: {case_id}")
    return row["doc_json"]


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _write_catalog(path, sources, used_names):
    indices, groups = {}, []
    for role in ("noise", "speech"):
        missing = used_names[role] - sources[role].keys()
        if missing:
            raise ValueError(f"DNS {role} source missing from catalog: {min(missing)}")
        used = sorted((sources[role][name] for name in used_names[role]), key=lambda s: s.relative_path)
        indices[role] = {source: index for index, source in enumerate(used)}
        rows = ",\n".join("    " + _compact([source.relative_path, source.sha256]) for source in used)
        groups.append(f'  "{role}": [\n{rows}\n  ]')
    payload = ("{\n" + ",\n".join(groups) + "\n}\n").encode("utf-8")
    path.write_bytes(payload)
    return indices, sha256(payload).hexdigest()


def _spans(pieces, indices):
    return [p if isinstance(p, int) else [indices[p.source], p.start, p.length] for p in pieces if p != 0]


def _write_split(bundle, split, entries, stream, sources, indices, renderer, *, prefix=""):
    (bundle / split).mkdir(exist_ok=True)
    shards = []
    for start in range(0, len(entries), _SHARD_SIZE):
        rows = []
        for case_id, position in entries[start:start + _SHARD_SIZE]:
            recipe = _recipe(stream, case_id, position)
            mix = legacy_mix(recipe, sources, renderer=renderer)
            rows.append(_compact({
                "case_id": case_id, "speech": _spans(mix.speech, indices["speech"]),
                "noise": _spans(mix.noise, indices["noise"]), "snr_db": mix.snr_db,
                "target_level_dbfs": mix.target_level_dbfs,
            }))
        relative = f"{split}/{prefix}{start // _SHARD_SIZE:03d}.json"
        payload = ("[\n" + ",\n".join(rows) + "\n]\n").encode("utf-8")
        (bundle / relative).write_bytes(payload)
        shards.append({"path": relative, "cases": len(rows), "sha256": sha256(payload).hexdigest()})
    return shards


def _write_manifest(path, manifest):
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def freeze_recipes(candidates, source_catalog, output, *, expected_cases=360000, valid_count=None, seed=None):
    """Write a new training-ready bundle from accepted recipe documents and source hashes."""
    candidates = Path(candidates)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Recipe destination already exists: {output}")
    generation_path = candidates.with_name("generation.json")
    generation = json.loads(generation_path.read_bytes()) if generation_path.is_file() else None
    renderer = DNS_KAISER_RENDERER if generation is not None else RENDERER
    if seed is None:
        seed = _SUBSET_SEED if generation is not None else _SEED
    if valid_count is None:
        valid_count = 3600 if generation is not None else 1024
    if type(seed) is not int or seed < 0:
        raise ValueError("DNS validation selection seed must be a nonnegative integer")
    catalog_bytes = Path(source_catalog).read_bytes()
    sources = _sources(json.loads(catalog_bytes), indexed=False)
    with candidates.open("rb") as stream:
        splits, accepted_hash = _split(stream, expected_cases, renderer)
        if generation is not None and (
                generation["renderer"], generation["count"], generation["accepted_sha256"],
                generation["sources_sha256"]) != (
                    renderer, expected_cases, accepted_hash, sha256(catalog_bytes).hexdigest()):
            raise ValueError("DNS generation metadata does not match the candidates and source catalog")
        subset = _subset(splits["valid"], valid_count, seed, renderer)

        dataset = "tf_locoformer.dns.accept_recipe.full_valid"
        selection = {"rule": "utt_id_90_10", "population": expected_cases}
        if generation is None:
            splits["valid"] = subset
            dataset = "tf_locoformer.dns.accept_recipe.research_valid_fixed"
            selection = {"rule": "utt_id_90_10_then_sha256_v1", "population": expected_cases, "seed": seed}

        used_names = {"noise": set(), "speech": set()}
        for entries in splits.values():
            for case_id, position in entries:
                recipe = _recipe(stream, case_id, position)
                for role, names in used_names.items():
                    names.update(p["name"] for p in recipe["sources"][role] if "name" in p)

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".automl-preparing-") as staging:
            bundle = Path(staging) / "bundle"
            bundle.mkdir()
            indices, catalog_hash = _write_catalog(bundle / "sources.json", sources, used_names)
            manifest = {
                "format": FORMAT, "dataset": dataset,
                "renderer": renderer, "sample_rate": SAMPLE_RATE, "teacher": "dry_clean",
                "selection": selection,
                "sources_sha256": catalog_hash,
                "splits": {split: _write_split(bundle, split, entries, stream, sources, indices, renderer)
                           for split, entries in splits.items()},
            }
            if generation is not None:
                manifest["generation"] = generation
            full_hash = _write_manifest(bundle / "manifest.json", manifest)
            if generation is not None:
                _write_manifest(bundle / "manifest_subset.json", {
                    **manifest,
                    "dataset": "tf_locoformer.dns.accept_recipe.subset_valid",
                    "selection": {
                        **selection,
                        "subset": {
                            "parent_manifest_sha256": full_hash, "method": "random.Random.sample",
                            "seed": seed, "pool_cases": len(splits["valid"]), "selected_cases": len(subset),
                            "order": "validation_order",
                        },
                    },
                    "splits": {
                        "train": manifest["splits"]["train"],
                        "valid": _write_split(bundle, "valid", subset, stream, sources, indices, renderer,
                                              prefix="subset-"),
                    },
                })
            bundle.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="JSONL of the complete accepted DNS recipe population")
    parser.add_argument("output", type=Path, help="new directory for the frozen JSON recipes")
    parser.add_argument("--sources", type=Path, help="source catalog (default: sources.json beside candidates)")
    parser.add_argument("--expected-cases", type=int, default=360000)
    parser.add_argument("--valid-count", type=int, help="subset size (default: 3600 for new candidates)")
    parser.add_argument("--seed", type=int, help="subset seed (default: 20261209 for new candidates)")
    args = parser.parse_args()
    catalog = args.sources if args.sources is not None else args.candidates.with_name("sources.json")
    freeze_recipes(args.candidates, catalog, args.output, expected_cases=args.expected_cases,
                   valid_count=args.valid_count, seed=args.seed)


if __name__ == "__main__":
    main()
