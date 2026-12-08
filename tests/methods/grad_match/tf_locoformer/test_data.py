"""Compare DNS rendering and epoch ordering with audio-db (8ed1ba3)."""

from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import pickle
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from automl.experiment import load_start_config
from automl.experiment.state import json_bytes

pytest.importorskip("torch")

from methods.grad_match.tf_locoformer.v1._checkpoint import replay_component_settings, validate_replay_components
from methods.grad_match.tf_locoformer.v1._dns_recipes import DEFAULT_RECIPE
from methods.grad_match.tf_locoformer.v1.data import DNSData
from methods.grad_match.tf_locoformer.v1.prepare_recipes import freeze_recipes
from methods.grad_match.tf_locoformer.v1.transform import DNSChunkTransform, transform_batch


PROJECT = Path(__file__).resolve().parents[4]
BUNDLED = PROJECT / "recipes/dns2020_tf_locoformer/manifest.json"
CONFIG = PROJECT / "configs/grad_match/tf_locoformer/v1"


def _wave_digest(array):
    assert array.dtype == np.float32
    assert np.isfinite(array).all()
    return sha256(array.astype("<f4", copy=False).tobytes()).hexdigest()


def _plan_digest(ranks):
    rows = [
        [[[chunk.sample_id, chunk.start, chunk.stop] for chunk in batch] for batch in rank]
        for rank in ranks
    ]
    return sha256(json_bytes(rows)).hexdigest()


@pytest.mark.parametrize(("dns_fixture", "noisy_hash", "clean_hash"), [
    (16000, "b28e402e1e2291f9cd36046d39fbf8ef1d8d30f8b302b1cec6303116b1110f50",
     "51b4e0f56b65c4222f87b9525c1b2da319ca40240bbcaca6b14842fa68edd619"),
    pytest.param(8000, "c2d12d089787dc1a9b145f3435cda277d79f1f075627f9640e786a8a4f379235",
                 "7fa5245bc2d228b75a7d559e852446031875214ff128b6e832bd51861ee0fc6e",
                 marks=pytest.mark.skipif(find_spec("soxr") is None, reason="requires soxr")),
], indirect=["dns_fixture"])
def test_dns_waveforms_match_audio_db(dns_fixture, noisy_hash, clean_hash):
    """Reference values come from audio-db's render_dns_pair with verify_on_read=True."""
    snapshot, corpus, ids = dns_fixture
    data = DNSData(snapshot, corpus)
    try:
        for split in ("train", "valid"):
            assert data.sample_ids(split) == tuple(ids[split])
        noisy, clean = data.load_pair(ids["train"][0])
        assert noisy.shape == clean.shape == (4096,)
        assert _wave_digest(noisy) == noisy_hash
        assert _wave_digest(clean) == clean_hash
    finally:
        data.close()


@pytest.mark.skipif(find_spec("resampy") is None, reason="requires resampy")
@pytest.mark.parametrize("dns_fixture", [8000], indirect=True)
def test_kaiser_recipe_matches_official_pcm16(dns_fixture, recipe_manifest):
    """Reference PCM16 hashes use Microsoft audiolib and librosa 0.9.2 kaiser_best."""
    _, corpus, ids = dns_fixture
    manifest = json.loads(recipe_manifest.read_bytes())
    manifest["renderer"] = "dns_pcm16_kaiser_best_v1"
    recipe_manifest.write_bytes(json_bytes(manifest))
    data = DNSData(recipe_manifest, corpus)
    try:
        noisy, clean = data.load_pair(ids["train"][0])
        assert _wave_digest(noisy) == "ba213b1f92d2677c07de3604bce0bf9c9e70c1a02896ab90aa904af8eb725630"
        assert _wave_digest(clean) == "3faf8f64002d399c8b73645aa4b2b09bca34a22839c43fd24a018693b85f7203"
    finally:
        data.close()


@pytest.mark.parametrize(("world_size", "epoch", "train_hash", "valid_hash"), [
    (1, 1, "32f258c4320a01bca94a94094db400bbf5b434eaa13e6022dae787f10a544fe4",
     "d4e36b6d416704cfa9d8213847c0455639b827aa067bd210300f65e605306c94"),
    (2, 3, "6d6631ac35196b15d00dcc08aef781c513b7c44efcb4f6a6242cf7aab1b64a6b",
     "b8f1f6597c27c34db04f1e980061309f27b997fa021854ee7a930378d4672e0a"),
    (4, 3, "883161bceaf5028567880fa26c1d181d8fc216792aaed29b07ea4da221ab4ccd",
     "1b5e6fdd8c28987a22d688caa2b0ef7d725f932998da1e1c42361259f4a7c4e7"),
])
def test_dns_chunk_plans_match_audio_db(dns_fixture, world_size, epoch, train_hash, valid_hash):
    """Hash the complete per-rank batch lists from audio-db's plan_chunk_epoch."""
    snapshot, corpus, _ = dns_fixture
    data = DNSData(snapshot, corpus, seed=11, chunk_length=512, num_samples_per_epoch=5,
                   num_cache_chunks=13)
    try:
        assert _plan_digest(data.training_batches(epoch, world_size, 4 // world_size)) == train_hash
        assert _plan_digest(data.validation_batches(epoch, world_size, 1)) == valid_hash
    finally:
        data.close()


def test_dns_chunk_transform_replays_recorded_intervals(dns_fixture):
    snapshot, corpus, _ = dns_fixture
    data = DNSData(snapshot, corpus, chunk_length=512, num_samples_per_epoch=4)
    transform = DNSChunkTransform({})
    try:
        refs = data.training_batches(1, 1, 4)[0][0]
        noisy, clean, conditions = transform_batch(data, refs, transform)
        recorded = json.loads(json_bytes(conditions))
        assert recorded == [{"start": ref.start, "stop": ref.stop} for ref in refs]
        legacy_noisy, legacy_clean = data.load_batch(refs)
        np.testing.assert_array_equal(noisy.numpy(), legacy_noisy.numpy())
        np.testing.assert_array_equal(clean.numpy(), legacy_clean.numpy())
    finally:
        data.close()

    restored_data = DNSData(snapshot, corpus)
    restored_transform = DNSChunkTransform({})
    try:
        for index, (ref, interval) in enumerate(zip(refs, recorded, strict=True)):
            pair = restored_data.load_pair(ref.sample_id)
            reproduced = restored_transform.apply(pair, reproduction=interval)
            assert reproduced.reproduction == interval
            for replayed, source, original in zip(reproduced.data, pair, (noisy[index], clean[index]), strict=True):
                expected = source[ref.start:ref.stop]
                assert np.isfinite(expected).all() and np.isfinite(replayed).all()
                np.testing.assert_array_equal(replayed, expected)
                np.testing.assert_array_equal(replayed, original.numpy())
    finally:
        restored_data.close()


def test_dns_snapshot_rejects_an_altered_recipe(dns_fixture):
    snapshot, corpus, _ = dns_fixture
    recipes = snapshot / "docs.jsonl"
    recipes.write_bytes(recipes.read_bytes().replace(b'"snr_db":7', b'"snr_db":8', 1))
    with pytest.raises(ValueError, match="snapshot hash mismatch.*docs"):
        DNSData(snapshot, corpus)


def test_dns_rejects_an_altered_source(dns_fixture):
    snapshot, corpus, ids = dns_fixture
    source = corpus / "datasets" / "noise" / "raw_noise.wav"
    with source.open("ab") as handle:
        handle.write(b"changed")
    data = DNSData(snapshot, corpus)
    try:
        with pytest.raises(ValueError, match="source SHA-256 mismatch"):
            data.load_pair(ids["train"][0])
    finally:
        data.close()


@pytest.mark.parametrize("recipe_manifest", [
    "tf_locoformer_dns_jsonl_v1", "tf_locoformer_dns_jsonl_v2", "tf_locoformer_dns_json_v1",
], indirect=True)
@pytest.mark.parametrize("dns_fixture", [16000, pytest.param(
    8000, marks=pytest.mark.skipif(find_spec("soxr") is None, reason="requires soxr"))], indirect=True)
def test_recipes_are_portable_and_preserve_case_ids(dns_fixture, recipe_manifest):
    snapshot, corpus, ids = dns_fixture
    reference = DNSData(snapshot, corpus)
    data = DNSData(recipe_manifest, corpus)
    try:
        for split, cases in ids.items():
            assert data.sample_ids(split) == tuple(cases)
            for case_id in cases:
                assert data.input_ids(case_id) == ("datasets/clean/raw_clean.wav", "datasets/noise/raw_noise.wav")
                for actual, expected in zip(data.load_pair(case_id), reference.load_pair(case_id), strict=True):
                    np.testing.assert_array_equal(actual, expected)
        # A spawned process must be able to seek to a different case after a parent read.
        worker = pickle.loads(pickle.dumps(data._snapshot))
        assert worker.mix(ids["valid"][-1]) == data._snapshot.mix(ids["valid"][-1])
    finally:
        data.close()
        reference.close()


def test_freeze_selects_from_utterance_id_tail_and_replays_the_same_cases(dns_fixture, recipe_manifest, tmp_path):
    snapshot, corpus, _ = dns_fixture
    rows = [json.loads(line) for line in (snapshot / "docs.jsonl").read_bytes().splitlines()]
    original_ids = [row["case_id"] for row in rows]
    for index, row in enumerate(rows):
        row["doc_json"]["draws"]["utt_id"] = f"reader_1_fileid_{index}"
        row["case_id"] = sha256(json_bytes(row["doc_json"])).hexdigest()
    case_ids = [row["case_id"] for row in rows]
    rows.append({"case_id": "test", "doc_json": {"recipe_version": 1, "sources": {"clean": {}, "noisy": {}}}})
    candidates = tmp_path / "candidates.jsonl"
    sources = recipe_manifest.with_name("sources.json")
    catalog = json.loads(sources.read_bytes())
    catalog["noise"].insert(0, ["datasets/noise/unused.wav", "0" * 64])
    sources.write_bytes(json_bytes(catalog))

    for name, order in (("first", rows), ("second", reversed(rows))):
        candidates.write_bytes(b"\n".join(map(json_bytes, order)))
        freeze_recipes(candidates, sources, tmp_path / name, expected_cases=12, valid_count=1)
    first = tmp_path / "first"
    for path in first.rglob("*.json"):
        assert path.read_bytes() == (tmp_path / "second" / path.relative_to(first)).read_bytes()
    assert json.loads((first / "manifest.json").read_bytes())["selection"] == {
        "rule": "utt_id_90_10_then_sha256_v1", "population": 12, "seed": 20261107,
    }
    assert b"unused.wav" not in (first / "sources.json").read_bytes()
    with pytest.raises(FileExistsError):
        freeze_recipes(candidates, sources, first)
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Expected 360000"):
        freeze_recipes(candidates, sources, rejected)
    rows[-1]["case_id"] = case_ids[8]
    candidates.write_bytes(b"\n".join(map(json_bytes, rows)))
    with pytest.raises(ValueError, match="also occurs in the test set"):
        freeze_recipes(candidates, sources, rejected, expected_cases=12, valid_count=1)
    assert not rejected.exists()
    candidates.unlink()

    data = DNSData(first / "manifest.json", corpus)
    assert data.sample_ids("train") == tuple(case_ids[i] for i in (0, 1, 10, 11, 2, 3, 4, 5, 6, 7))
    selected = min((8, 9), key=lambda i: sha256(b"20261107\n" + case_ids[i].encode()).digest())
    assert data.sample_ids("valid") == (case_ids[selected],)
    reference = DNSData(snapshot, corpus)
    for actual, expected in zip(data.load_pair(case_ids[selected]), reference.load_pair(original_ids[selected]),
                                strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("name", ["sources.json", "train/001.json"])
def test_manifest_checks_all_files_even_with_a_train_limit(dns_fixture, recipe_manifest, name):
    _, corpus, _ = dns_fixture
    path = recipe_manifest.parent / name
    # Trailing JSON whitespace changes the file digest without changing the parsed value.
    path.write_bytes(path.read_bytes().rstrip(b"\n") + b" \n")
    with pytest.raises(ValueError, match="hash mismatch"):
        DNSData(recipe_manifest, corpus, train_limit=1)


def test_recipe_rechecks_a_flat_shard_with_an_explicit_case_id(dns_fixture, recipe_manifest):
    _, corpus, ids = dns_fixture
    manifest = json.loads(recipe_manifest.read_bytes())
    entry = manifest["splits"]["train"][0]
    shard = recipe_manifest.parent / "train-000.json"
    (recipe_manifest.parent / entry["path"]).rename(shard)
    entry["path"] = shard.name
    recipe_manifest.write_bytes(json_bytes(manifest))
    data = DNSData(recipe_manifest, corpus)
    shard.write_bytes(shard.read_bytes().replace(b'"snr_db":7', b'"snr_db":8', 1))
    with pytest.raises(ValueError, match="does not match case"):
        data.load_pair(ids["train"][0])


@pytest.mark.parametrize("recipe_manifest", ["tf_locoformer_dns_jsonl_v1", "tf_locoformer_dns_jsonl_v2"],
                         indirect=True)
def test_legacy_recipe_rechecks_the_whole_line(dns_fixture, recipe_manifest):
    _, corpus, ids = dns_fixture
    data = DNSData(recipe_manifest, corpus)
    shard = recipe_manifest.parent / "train/000.jsonl"
    shard.write_bytes(shard.read_bytes().replace(b"\n", b" \n", 1))
    with pytest.raises(ValueError, match="does not match case"):
        data.load_pair(ids["train"][0])


def test_recipe_rejects_trailing_json_after_an_array(dns_fixture, recipe_manifest):
    _, corpus, _ = dns_fixture
    manifest = json.loads(recipe_manifest.read_bytes())
    shard = manifest["splits"]["train"][0]
    path = recipe_manifest.parent / shard["path"]
    content = path.read_bytes() + b"{}"
    path.write_bytes(content)
    shard["sha256"] = sha256(content).hexdigest()
    recipe_manifest.write_bytes(json_bytes(manifest))
    with pytest.raises(ValueError, match="end of DNS recipe array"):
        DNSData(recipe_manifest, corpus, train_limit=1)


@pytest.mark.parametrize(("pieces", "message"), [([[-1, 0, 4096]], "source index"),
                                                  ([[0, 0, 4095]], "same positive number")])
def test_compact_recipe_rejects_invalid_spans(dns_fixture, recipe_manifest, pieces, message):
    _, corpus, _ = dns_fixture
    manifest = json.loads(recipe_manifest.read_bytes())
    shard = manifest["splits"]["train"][0]
    path = recipe_manifest.parent / shard["path"]
    rows = json.loads(path.read_bytes())
    rows[0]["noise"] = pieces
    content = json_bytes(rows) + b"\n"
    path.write_bytes(content)
    shard["sha256"] = sha256(content).hexdigest()
    recipe_manifest.write_bytes(json_bytes(manifest))
    with pytest.raises(ValueError, match=message):
        DNSData(recipe_manifest, corpus)


def _update_order(ranks):
    return tuple(chunk for update in zip(*ranks, strict=True) for batch in update for chunk in batch)


def test_dns_recipe_order_survives_sharding_over_fewer_devices(dns_fixture):
    snapshot, corpus, _ = dns_fixture
    data = DNSData(snapshot, corpus, seed=11, chunk_length=512, num_samples_per_epoch=5,
                   num_cache_chunks=13, recipe_world_size=4)
    try:
        train = data.training_batches(3, 4, 1)
        valid = data.validation_batches(3, 4, 1)
        assert _plan_digest(train) == "883161bceaf5028567880fa26c1d181d8fc216792aaed29b07ea4da221ab4ccd"
        assert _plan_digest(valid) == "1b5e6fdd8c28987a22d688caa2b0ef7d725f932998da1e1c42361259f4a7c4e7"
        for world_size in (1, 2):
            assert _update_order(data.training_batches(3, world_size, 4 // world_size)) == _update_order(train)
            assert _update_order(data.validation_batches(3, world_size, 1)) == _update_order(valid)
        with pytest.raises(ValueError, match="divisible"):
            data.training_batches(3, 1, 3)
    finally:
        data.close()


@pytest.fixture(scope="module")
def bundled_data():
    corpus = os.environ.get("TF_LOCOFORMER_TEST_DNS_CORPUS", "data/corpora/dns_challenge_2020")
    data = DNSData(BUNDLED, Path(corpus))
    try:
        yield data
    finally:
        data.close()


def test_bundled_json_files_are_grouped_by_recipe_and_split():
    root = BUNDLED.parent
    assert root.parent == PROJECT / "recipes"
    assert {p.name for p in root.iterdir()} == {
        "manifest.json", "manifest_subset.json", "sources.json", "train", "valid",
    }
    manifests = [json.loads(path.read_bytes()) for path in (BUNDLED, root / "manifest_subset.json")]
    for split in ("train", "valid"):
        shards = {root / shard["path"]: shard
                  for manifest in manifests for shard in manifest["splits"][split]}
        assert set((root / split).iterdir()) == shards.keys()
        for path, shard in shards.items():
            assert path.suffix == ".json" and path.parent == root / split
            payload = path.read_bytes()
            assert sha256(payload).hexdigest() == shard["sha256"]
            cases = json.loads(payload)
            assert isinstance(cases, list) and len(cases) == shard["cases"]


def test_configs_pin_full_and_fixed_subset_recipes():
    train = load_start_config(CONFIG / "train.yaml")
    train_subset = load_start_config(CONFIG / "train_subset.yaml")
    evaluate = load_start_config(CONFIG / "evaluate.yaml")
    evaluate_subset = load_start_config(CONFIG / "evaluate_subset.yaml")
    manifests = []
    for training, evaluation, path, valid_cases in (
        (train, evaluate, BUNDLED, 36000),
        (train_subset, evaluate_subset, BUNDLED.with_name("manifest_subset.json"), 3600),
    ):
        training_parts = {part["name"]: part for part in training["components"]}
        evaluation_parts = {part["name"]: part for part in evaluation["components"]}
        for name in ("dataset", "model", "transform"):
            assert training_parts[name] == evaluation_parts[name]
        settings = training_parts["dataset"]["settings"]
        assert "valid_limit" not in settings and "train_limit" not in settings
        assert settings["recipe_world_size"] == 4
        assert PROJECT / settings["recipe_path"] == path
        payload = path.read_bytes()
        assert sha256(payload).hexdigest() == settings["recipe_sha256"]
        manifest = json.loads(payload)
        assert manifest["renderer"] == "dns_pcm16_kaiser_best_v1"
        assert sum(shard["cases"] for shard in manifest["splits"]["train"]) == 324000
        assert sum(shard["cases"] for shard in manifest["splits"]["valid"]) == valid_cases
        manifests.append(manifest)

    full, subset = manifests
    assert subset["selection"]["subset"]["parent_manifest_sha256"] == sha256(BUNDLED.read_bytes()).hexdigest()
    assert full["sources_sha256"] == subset["sources_sha256"]
    assert full["splits"]["train"] == subset["splits"]["train"]
    for full_config, subset_config in ((train, train_subset), (evaluate, evaluate_subset)):
        dataset_settings = next(part["settings"] for part in full_config["components"] if part["name"] == "dataset")
        assert dataset_settings["recipe_path"] == DEFAULT_RECIPE
        for config in (full_config, subset_config):
            settings = next(part["settings"] for part in config["components"] if part["name"] == "dataset")
            del settings["recipe_path"], settings["recipe_sha256"]
        assert full_config == subset_config


def test_legacy_checkpoints_require_their_frozen_validation_protocol():
    current = replay_component_settings(SimpleNamespace(settings={}), SimpleNamespace(data_settings={}), {})
    validate_replay_components(current, current)
    legacy = current.copy()
    del legacy["validation_protocol"]
    with pytest.raises(ValueError, match="different validation protocol"):
        validate_replay_components(legacy, current)


def test_bundled_recipe_preserves_all_reference_cases_and_order(bundled_data):
    assert bundled_data.snapshot_hash == "5dad50f3fb0c6af297d17b918e9461fad673427b8f84b1f030208d2b89c0ccbf"
    assert bundled_data.corpus_digest == "068aff558995f1178cf6adb1d5f2e1da38eecbf59cd499a7c7eea7b71f52cfb7"
    for split, count, digest in (
        ("train", 324000, "e7857e90d1bb18d4b53e3ba2c04afedc7a01f94f8e3c42bfb1f3d1bf011e7b37"),
        ("valid", 36000, "0f10ae5ac3a0539a38e90133f9e380a2aa1eefa4ec27cf51dcd88efbe26cd55d"),
    ):
        ids = bundled_data.sample_ids(split)
        assert len(ids) == count
        assert sha256("".join(ids).encode("ascii")).hexdigest() == digest

    subset = json.loads(BUNDLED.with_name("manifest_subset.json").read_bytes())
    subset_ids = [row["case_id"] for shard in subset["splits"]["valid"]
                  for row in json.loads((BUNDLED.parent / shard["path"]).read_bytes())]
    valid_ids = bundled_data.sample_ids("valid")
    sampled = set(Random(20261209).sample(valid_ids, 3600))
    assert subset_ids == [case_id for case_id in valid_ids if case_id in sampled]


def test_bundled_source_catalog_contains_only_referenced_files(bundled_data):
    catalog = json.loads((BUNDLED.parent / "sources.json").read_bytes())
    paths = {path for sources in catalog.values() for path, _ in sources}
    referenced = {path for split in ("train", "valid") for case in bundled_data.sample_ids(split)
                  for path in bundled_data.input_ids(case)}
    assert paths == referenced


def test_bundled_dns_waveforms_and_chunk_plans_match_reference(bundled_data):
    """Replay a 30-second pair and the fixed recipe's chunk plans."""
    if not os.environ.get("TF_LOCOFORMER_TEST_DNS_CORPUS"):
        pytest.skip("Set TF_LOCOFORMER_TEST_DNS_CORPUS")
    # The reference pair includes a 48 kHz source resampled to 16 kHz.
    sample_id = "836fc006d70a94dfa4ea64270138cb8fa505c3a36f24618ffcd6e4e55c93c55d"
    noisy, clean = bundled_data.load_pair(sample_id)
    assert noisy.shape == clean.shape == (480000,)
    assert _wave_digest(noisy) == "dee3cfa819992e476316d38745945d439977a7577569e2983dfedbcb6d3b3f66"
    assert _wave_digest(clean) == "9f1e6954794b1bcdf2a6c98f02a11afe9f4ec566debe1fa416d3e8f7df50c8b7"

    assert _plan_digest(bundled_data.training_batches(1, 1, 4)) == (
        "b89a7ea100e8763608531d023a73ba6ce094b409c08835549c6fc7874ea74c10"
    )
    assert _plan_digest(bundled_data.training_batches(2, 4, 1)) == (
        "5e4f7cda08aefe7e303520c94046a6da2bbae619506c429ace25d8acd3a22d45"
    )
    assert _plan_digest(bundled_data.validation_batches(2, 4, 1)) == (
        "b69f338b432c0d87c4b6f00a29e106ad148ebb75e4337232546fa66b41c92138"
    )
