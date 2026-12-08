"""Read the audio-db DNS recipe snapshot parts used for training and validation."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from automl.experiment.state import json_bytes


ALGORITHM = "pregenerated.dns_tflocoformer"
RENDERER = "dns_pcm16_accept_v2"
RETRY_POLICY = "deterministic_case_stream_v1"
DNS_KAISER_RENDERER = "dns_pcm16_kaiser_best_v1"
DNS_SHARED_RETRY_POLICY = "shared_cursors_dns_challenge_v1"
SAMPLE_RATE = 16000


@dataclass(frozen=True, slots=True)
class Source:
    relative_path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class SourceSpan:
    source: Source
    start: int
    length: int
    expected_rate: int | None = None

    def __post_init__(self):
        if type(self.start) is not int or self.start < 0 or type(self.length) is not int or self.length < 1:
            raise ValueError(f"Invalid DNS source span in {self.source.relative_path}")
        if self.expected_rate is not None and (type(self.expected_rate) is not int or self.expected_rate < 1):
            raise ValueError(f"Invalid DNS source rate in {self.source.relative_path}")


@dataclass(frozen=True, slots=True)
class MixRecipe:
    # An integer in either signal is a run of silent samples at the output rate.
    speech: tuple[SourceSpan | int, ...]
    noise: tuple[SourceSpan | int, ...]
    snr_db: float
    target_level_dbfs: float

    def __post_init__(self):
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (self.snr_db, self.target_level_dbfs)):
            raise ValueError("Invalid DNS mixing level")

    @property
    def frames(self):
        speech, noise = (sum(p if isinstance(p, int) else p.length for p in signal)
                         for signal in (self.speech, self.noise))
        if speech < 1 or speech != noise:
            raise ValueError("DNS speech and noise must cover the same positive number of samples")
        return speech


def _legacy_signal(pieces, sources):
    signal = []
    for piece in pieces:
        if "silence" in piece:
            size = piece["silence"]
            if type(size) is not int or size < 0:
                raise ValueError("Invalid DNS silence length")
            signal.append(size)
        else:
            signal.append(SourceSpan(sources[piece["name"]], piece["start"], piece["length"],
                                     piece.get("source_rate", SAMPLE_RATE)))
    return tuple(signal)


def legacy_mix(recipe, sources, *, renderer=RENDERER):
    draws = recipe["draws"]
    versions = {RENDERER: (1, RETRY_POLICY), DNS_KAISER_RENDERER: (2, DNS_SHARED_RETRY_POLICY)}
    if (recipe["algorithm"] != ALGORITHM
            or recipe["realization_version"] != 1 or recipe["sample_rate"] != SAMPLE_RATE
            or draws["renderer"] != renderer
            or (recipe["algorithm_version"], draws["retry_policy"]) != versions.get(renderer)):
        raise ValueError("Unsupported DNS recipe")
    mix = MixRecipe(_legacy_signal(recipe["sources"]["speech"], sources["speech"]),
                    _legacy_signal(recipe["sources"]["noise"], sources["noise"]),
                    draws["snr_db"], draws["target_level_dbfs"])
    output = recipe["output"]
    if type(output["length"]) is not int or output != {"length": mix.frames, "teacher": "dry_clean"}:
        raise ValueError("DNS recipe spans do not match its declared output")
    return mix


def _digest(value):
    return sha256(json_bytes(value)).hexdigest()


def _check_digest(actual, expected, name):
    if actual != expected:
        raise ValueError(f"DNS snapshot hash mismatch for {name}")


def _column(archive, name, kind):
    if kind == "int":
        return archive[name].tolist()
    if kind == "optional_int":
        return [value if present else None for value, present in
                zip(archive[name].tolist(), archive[f"{name}_present"].tolist(), strict=True)]
    packed = archive[f"{name}_data"].tobytes()
    starts = archive[f"{name}_start"].tolist()
    ends = archive[f"{name}_end"].tolist()
    return [packed[start:end].decode("utf-8") if start >= 0 else None
            for start, end in zip(starts, ends, strict=True)]


def _verified_rows(directory, part, expected, fields):
    """Hash the same canonical JSON rows as audio-db, regardless of ZIP metadata."""
    with np.load(directory / f"{part}.npz", allow_pickle=False) as archive:
        columns = [_column(archive, name, kind) for name, kind in fields.items()]
    digest = sha256(b"[")
    for index, values in enumerate(zip(*columns, strict=True)):
        row = dict(zip(fields, values, strict=True))
        if index:
            digest.update(b",")
        digest.update(json_bytes(row))
        yield row
    digest.update(b"]")
    _check_digest(digest.hexdigest(), expected, part)


def _case_ids(directory, expected, bindings, limits):
    slots = {binding["case_set_id"]: binding["slot"].removesuffix(".cases")
             for binding in bindings if binding["slot"] in ("train.cases", "valid.cases")}
    split_rows = {split: [] for split in limits}
    fields = {"case_set_id": "str", "case_id": "str", "position": "int"}
    for row in _verified_rows(directory, "case_set_items", expected, fields):
        split = slots.get(row["case_set_id"])
        if split is not None:
            split_rows[split].append((row["position"], row["case_id"]))

    splits = {}
    for split, rows in split_rows.items():
        rows.sort()
        if not rows or any(position != index for index, (position, _) in enumerate(rows)):
            raise ValueError(f"DNS snapshot has invalid {split} case positions")
        case_ids = tuple(case_id for _, case_id in rows[:limits[split]])
        if len(set(case_ids)) != len(case_ids):
            raise ValueError(f"DNS snapshot contains repeated {split} case IDs")
        splits[split] = case_ids
    if not set(splits["train"]).isdisjoint(splits["valid"]):
        raise ValueError("DNS training and validation case IDs overlap")
    return splits


def _case_lengths(directory, expected, selected):
    fields = dict.fromkeys(("case_id", "doc_kind", "case_role", "protocol_id", "teacher_kind",
                            "speaker_id", "utterance_key", "clean_asset_id", "noisy_asset_id",
                            "noise_asset_id", "build_id"), "str")
    fields.update(sample_rate="int", frames="optional_int", gen_index="optional_int")
    lengths = {}
    for row in _verified_rows(directory, "cases", expected, fields):
        case_id = row["case_id"]
        if case_id not in selected:
            continue
        if (row["doc_kind"] != "realization_v1" or row["sample_rate"] != SAMPLE_RATE
                or row["teacher_kind"] != "dry_clean" or not row["frames"] or row["frames"] < 1):
            raise ValueError(f"Invalid DNS generated pair {case_id}")
        lengths[case_id] = row["frames"]
    if lengths.keys() != selected:
        raise ValueError("DNS snapshot is missing case metadata")
    return lengths


def _sources(directory, expected):
    fields = dict.fromkeys(("asset_id", "rel_path", "sha256", "integrity"), "str")
    fields.update(sample_rate="int", frames="int", channels="int")
    roles = {"speech": "DNS2020/datasets/clean/", "noise": "DNS2020/datasets/noise/"}
    sources = {role: {} for role in roles}
    for row in _verified_rows(directory, "assets", expected, fields):
        relative = row["rel_path"]
        for role, prefix in roles.items():
            if relative.startswith(prefix):
                path = Path(relative.removeprefix("DNS2020/"))
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid DNS source path {relative}")
                if row["integrity"] != "sha256" or not row["sha256"]:
                    raise ValueError(f"DNS source {relative} has no verified SHA-256")
                if path.name in sources[role]:
                    raise ValueError(f"Duplicate DNS {role} filename {path.name}")
                sources[role][path.name] = Source(path.as_posix(), row["sha256"])
    if not all(sources.values()):
        raise ValueError("DNS snapshot requires both speech and noise source pools")
    return sources


def _document_offsets(path, expected, selected):
    # audio-db writes canonical JSON, one object per line with case_id first.
    # Verify the canonical array hash while indexing byte offsets for lazy rendering.
    case_prefix = b'{"case_id":"'
    case_end = len(case_prefix) + 64
    digest = sha256(b"[")
    offsets = {}
    offset = 0
    with path.open("rb") as handle:
        for line in handle:
            record = line.removesuffix(b"\n")
            if not record.startswith(case_prefix) or record[case_end:case_end+1] != b'"':
                raise ValueError(f"Malformed DNS snapshot recipe at offset {offset}")
            case_id = record[len(case_prefix):case_end].decode("ascii")
            if case_id in selected:
                if case_id in offsets:
                    raise ValueError(f"Repeated DNS snapshot recipe {case_id}")
                offsets[case_id] = offset
            if offset:
                digest.update(b",")
            digest.update(record)
            offset += len(line)
    digest.update(b"]")
    _check_digest(digest.hexdigest(), expected, "docs")
    if offsets.keys() != selected:
        raise ValueError("DNS snapshot is missing required recipe documents")
    return offsets


class DNSSnapshot:
    format = "reproduction_snapshot_v1"
    renderer = RENDERER

    def __init__(self, directory, *, train_limit, valid_limit):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if (manifest["schema_version"] != "1"
                or manifest["provenance"]["format"] != "reproduction_snapshot_v1"):
            raise ValueError("Expected an audio-db reproduction_snapshot_v1 DNS snapshot")
        files = manifest["files"]
        self.snapshot_hash = manifest["snapshot_hash"]
        _check_digest(_digest(files), self.snapshot_hash, "manifest")
        dataset = json.loads((directory / "dataset.json").read_bytes())
        _check_digest(_digest(dataset), files["dataset"], "dataset")
        rule = dataset["rule_json"]
        if (dataset["algorithm"] != ALGORITHM or dataset["algorithm_version"] != 1
                or dataset["declared_status"] != "ready" or dataset["selection_uses_test"]
                or rule["delivery"] != "on_demand" or rule["teacher"] != "dry_clean"
                or rule["sample_rate"] != SAMPLE_RATE or rule["renderer"] != RENDERER
                or rule["retry_policy"] != RETRY_POLICY):
            raise ValueError("Expected a ready on-demand TF-Locoformer DNS acceptance snapshot")
        self.name = dataset["name"]
        self.corpus_digest = files["assets"]
        self.splits = _case_ids(directory, files["case_set_items"], dataset["bindings"],
                                {"train": train_limit, "valid": valid_limit})
        selected = set(self.splits["train"]) | set(self.splits["valid"])
        self.lengths = _case_lengths(directory, files["cases"], selected)
        self.sources = _sources(directory, self.corpus_digest)
        self.documents = directory / "docs.jsonl"
        self._offsets = _document_offsets(self.documents, files["docs"], selected)

    def recipe(self, case_id):
        with self.documents.open("rb") as handle:
            handle.seek(self._offsets[case_id])
            row = json.loads(handle.readline())
        recipe = row["doc_json"]
        if row["case_id"] != case_id or _digest(recipe) != case_id:
            raise ValueError(f"DNS recipe does not match case {case_id}")
        return recipe

    def input_ids(self, case_id):
        return (case_id,)

    def mix(self, case_id):
        recipe = self.recipe(case_id)
        if recipe["output"]["length"] != self.lengths[case_id]:
            raise ValueError(f"DNS case length differs from the snapshot for {case_id}")
        return legacy_mix(recipe, self.sources)
