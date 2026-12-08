"""Small DNS recipe snapshots with generated PCM16 source files."""

import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from automl.experiment.state import json_bytes


def _digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def _write_columns(path, rows):
    columns = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        if any(isinstance(value, int) for value in values):
            columns[name] = np.asarray(values, dtype=np.int64)
            if name in {"frames", "gen_index"} and path.stem == "cases":
                columns[f"{name}_present"] = np.ones(len(values), dtype=bool)
        else:
            data, starts, ends = bytearray(), [], []
            for value in values:
                starts.append(len(data) if value is not None else -1)
                if value is not None:
                    data.extend(value.encode())
                ends.append(len(data) if value is not None else -1)
            columns[f"{name}_data"] = np.frombuffer(bytes(data), dtype=np.uint8)
            columns[f"{name}_start"] = np.asarray(starts, dtype=np.int64)
            columns[f"{name}_end"] = np.asarray(ends, dtype=np.int64)
    np.savez(path, **columns)


def _raw_wav(corpus, role, waveform, rate):
    path = corpus / "datasets" / role / f"raw_{role}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, waveform.astype(np.int16), rate, subtype="PCM_16")
    relative = f"DNS2020/{path.relative_to(corpus).as_posix()}"
    return {
        "asset_id": f"corpora/{relative}", "rel_path": relative,
        "sample_rate": rate, "frames": len(waveform), "channels": 1,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "integrity": "sha256",
    }


def _make_fixture(root, *, noise_rate=16000):
    snapshot, corpus = root / "snapshot", root / "DNS2020"
    snapshot.mkdir()
    ticks = np.arange(6400)
    assets = [
        _raw_wav(corpus, "clean", (ticks * 541) % 8191 - 4095, 16000),
        _raw_wav(corpus, "noise", (ticks * 313) % 6151 - 3075, noise_rate),
    ]
    spec = {"train": (4096, 2048, 1024, 512, 1536, 768, 3432, 704),
            "valid": (2753, 1987, 2080, 1024)}
    renderer = "dns_pcm16_accept_v2"
    retry = "deterministic_case_stream_v1"
    algorithm = "pregenerated.dns_tflocoformer"
    dataset = {
        "algorithm": algorithm, "algorithm_version": 1, "declared_status": "ready",
        "name": "tf_locoformer.dns.fixture", "selection_uses_test": False,
        "bindings": [{"slot": f"{split}.cases", "case_set_id": split}
                     for split in spec],
        "rule_json": {
            "delivery": "on_demand", "teacher": "dry_clean", "sample_rate": 16000,
            "renderer": renderer, "retry_policy": retry,
        },
    }
    cases, items, docs = [], [], []
    ids = {split: [] for split in spec}
    for split, lengths in spec.items():
        for position, length in enumerate(lengths):
            index = len(cases)
            recipe = {
                "algorithm": algorithm, "algorithm_version": 1, "realization_version": 1,
                "sample_rate": 16000, "output": {"length": length, "teacher": "dry_clean"},
                "draws": {"gen_index": index, "renderer": renderer, "retry_policy": retry,
                          "snr_db": 7, "target_level_dbfs": -18},
                "sources": {
                    "speech": [
                        {"name": "raw_clean.wav", "source_rate": 16000,
                         "start": 47 + index, "length": length // 2},
                        {"silence": 23},
                        {"name": "raw_clean.wav", "source_rate": 16000,
                         "start": 1901 + index, "length": length - length // 2 - 23},
                    ],
                    "noise": [{"name": "raw_noise.wav", "source_rate": noise_rate,
                               "start": 117 + index, "length": length}],
                },
            }
            case_id = _digest(recipe)
            ids[split].append(case_id)
            items.append({"case_id": case_id, "case_set_id": split, "position": position})
            docs.append({"case_id": case_id, "doc_json": recipe})
            cases.append(dict.fromkeys(("speaker_id", "clean_asset_id", "noisy_asset_id",
                                        "noise_asset_id", "build_id")) | {
                "case_id": case_id, "doc_kind": "realization_v1", "case_role": "generated",
                "protocol_id": "synthetic_dns", "teacher_kind": "dry_clean",
                "sample_rate": 16000, "frames": length, "gen_index": index,
                "utterance_key": f"{split}-{position}",
            })
    items.reverse()  # List order follows position, independently of the NPZ row order.
    members = [{"material_set_id": "all", "position": i, "asset_id": asset["asset_id"],
                "group_key": None} for i, asset in enumerate(assets)]
    parts = {"dataset": dataset, "assets": assets, "cases": cases, "case_set_items": items,
             "docs": docs, "generated": [], "material_set_members": members}
    for name in ("assets", "cases", "case_set_items", "material_set_members"):
        _write_columns(snapshot / f"{name}.npz", parts[name])
    (snapshot / "dataset.json").write_bytes(json_bytes(dataset))
    (snapshot / "generated.json").write_bytes(b"[]")
    (snapshot / "docs.jsonl").write_bytes(b"\n".join(map(json_bytes, docs)) + b"\n")
    files = {name: _digest(part) for name, part in parts.items()}
    (snapshot / "manifest.json").write_bytes(json_bytes({
        "schema_version": "1", "provenance": {"format": "reproduction_snapshot_v1"},
        "files": files, "snapshot_hash": _digest(files),
    }))
    return snapshot, corpus, ids


@pytest.fixture
def dns_fixture(tmp_path, request):
    return _make_fixture(tmp_path, noise_rate=getattr(request, "param", 16000))


@pytest.fixture
def recipe_manifest(dns_fixture, tmp_path, request):
    snapshot, corpus, ids = dns_fixture
    docs = {row["case_id"]: row["doc_json"] for row in
            map(json.loads, (snapshot / "docs.jsonl").read_bytes().splitlines())}
    sources = {}
    for role, kind in (("speech", "clean"), ("noise", "noise")):
        source = corpus / f"datasets/{kind}/raw_{kind}.wav"
        sources[role] = [[source.relative_to(corpus).as_posix(), hashlib.sha256(source.read_bytes()).hexdigest()]]
    root = tmp_path / "recipes"
    root.mkdir()
    catalog = json_bytes(sources) + b"\n"
    (root / "sources.json").write_bytes(catalog)
    format_name = getattr(request, "param", "tf_locoformer_dns_json_v1")
    arrays = format_name == "tf_locoformer_dns_json_v1"
    settings = {}
    if format_name != "tf_locoformer_dns_jsonl_v1":
        settings.update(renderer="dns_pcm16_accept_v2", sample_rate=16000, teacher="dry_clean")
        for case_id, doc in docs.items():
            row = {"case_id": case_id, "snr_db": doc["draws"]["snr_db"],
                   "target_level_dbfs": doc["draws"]["target_level_dbfs"]}
            for role, pieces in doc["sources"].items():
                row[role] = [p["silence"] if "silence" in p else [0, p["start"], p["length"]]
                             for p in pieces]
            docs[case_id] = row
    splits = {}
    for split, items in ids.items():
        (root / split).mkdir()
        splits[split] = []
        for start in range(0, len(items), 3):
            rows = [docs[case_id] for case_id in items[start:start + 3]]
            stem = root / split / f"{start // 3:03}"
            if arrays:
                path = stem.with_suffix(".json")
                content = json_bytes(rows) + b"\n"
            else:
                path = stem.with_suffix(".jsonl")
                content = b"\n".join(map(json_bytes, rows)) + b"\n"
            path.write_bytes(content)
            splits[split].append({"path": path.relative_to(root).as_posix(), "cases": len(rows),
                                  "sha256": hashlib.sha256(content).hexdigest()})
    manifest = root / "manifest.json"
    manifest.write_bytes(json_bytes({
        "format": format_name, "dataset": "tf_locoformer.dns.fixture", **settings,
        "sources_sha256": hashlib.sha256(catalog).hexdigest(), "splits": splits,
    }) + b"\n")
    return manifest
