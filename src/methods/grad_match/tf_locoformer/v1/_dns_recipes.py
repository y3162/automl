"""Read the frozen DNS train/validation cases listed in a manifest."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from automl.dataset.catalog import check_digest

from ._dns_snapshot import (
    DNS_KAISER_RENDERER, RENDERER, SAMPLE_RATE, MixRecipe, Source, SourceSpan, _check_digest, _digest, legacy_mix,
)


FORMAT = "tf_locoformer_dns_json_v1"
COMPACT_JSONL_FORMAT = "tf_locoformer_dns_jsonl_v2"
LEGACY_FORMAT = "tf_locoformer_dns_jsonl_v1"
DEFAULT_RECIPE = "recipes/dns2020_tf_locoformer/manifest.json"
_WHITESPACE = re.compile(r"[ \t\r\n]*")


def _array_rows(payload):
    """Yield the byte offset, original bytes and decoded value of each array element."""
    source = payload.decode("utf-8")
    cursor = _WHITESPACE.match(source).end()
    if source[cursor:cursor + 1] != "[":
        raise ValueError("Expected a JSON array of DNS cases")
    cursor = _WHITESPACE.match(source, cursor + 1).end()
    offset = cursor
    decode = json.JSONDecoder().raw_decode
    if source[cursor:cursor + 1] != "]":
        while True:
            value, end = decode(source, cursor)
            row = source[cursor:end].encode("utf-8")
            yield offset, row, value
            separator = _WHITESPACE.match(source, end).end()
            if source[separator:separator + 1] != ",":
                cursor = separator
                break
            cursor = _WHITESPACE.match(source, separator + 1).end()
            # Separators and JSON whitespace are single-byte UTF-8.
            offset += len(row) + cursor - end
    if source[cursor:cursor + 1] != "]" or _WHITESPACE.match(source, cursor + 1).end() != len(source):
        raise ValueError("Invalid end of DNS recipe array")


def _jsonl_rows(payload):
    offset = 0
    for line in BytesIO(payload):
        yield offset, line.rstrip(b"\r\n"), None
        offset += len(line)


def _sources(catalog, *, indexed):
    result = {}
    for role, directory in (("speech", "clean"), ("noise", "noise")):
        pool = {}
        for relative, digest in catalog[role]:
            path = Path(relative)
            if path.parts[:2] != ("datasets", directory) or ".." in path.parts or path.name in pool:
                raise ValueError(f"Invalid DNS {role} source: {relative}")
            check_digest(digest)
            pool[path.name] = Source(relative, digest)
        result[role] = tuple(pool.values()) if indexed else pool
    return result


def _signal(pieces, sources):
    if not isinstance(pieces, list):
        raise ValueError("Expected an array of DNS source spans")
    signal = []
    for piece in pieces:
        if type(piece) is int and piece > 0:
            signal.append(piece)
        elif isinstance(piece, list) and len(piece) == 3:
            index, start, length = piece
            if type(index) is not int or not 0 <= index < len(sources):
                raise ValueError(f"Invalid DNS source index {index}")
            signal.append(SourceSpan(sources[index], start, length))
        else:
            raise ValueError(f"Expected a DNS source span or a positive silence length, got {piece!r}")
    return tuple(signal)


class DNSRecipes:
    """Index byte offsets so each training process can seek directly to its cases."""

    def __init__(self, path, *, train_limit, valid_limit):
        path = Path(path).resolve()
        payload = path.read_bytes()
        self.snapshot_hash = sha256(payload).hexdigest()
        manifest = json.loads(payload)
        self.format = manifest["format"]
        if (self.format not in (FORMAT, COMPACT_JSONL_FORMAT, LEGACY_FORMAT)
                or set(manifest["splits"]) != {"train", "valid"}):
            raise ValueError("Invalid TF-Locoformer DNS recipe manifest")
        self.renderer = RENDERER if self.format == LEGACY_FORMAT else manifest["renderer"]
        if self.format != LEGACY_FORMAT and (self.renderer not in (RENDERER, DNS_KAISER_RENDERER)
                or (manifest["sample_rate"], manifest["teacher"]) != (SAMPLE_RATE, "dry_clean")):
            raise ValueError("Unsupported TF-Locoformer DNS rendering settings")
        self.name = manifest["dataset"]
        source_bytes = (path.parent / "sources.json").read_bytes()
        _check_digest(sha256(source_bytes).hexdigest(), manifest["sources_sha256"], "sources.json")
        catalog = json.loads(source_bytes)
        self.corpus_digest = _digest(catalog)
        self.sources = _sources(catalog, indexed=self.format != LEGACY_FORMAT)
        self.splits = {}
        self.lengths = {}
        self._locations = {}
        self._inputs = {}
        seen = set()
        for split, limit in (("train", train_limit), ("valid", valid_limit)):
            ids = []
            for shard in manifest["splits"][split]:
                relative = Path(shard["path"])
                if self.format == FORMAT:
                    valid_path = relative.parent in (Path("."), Path(split)) and relative.suffix == ".json"
                else:
                    valid_path = (relative.parts[:1] == (split,) and ".." not in relative.parts
                                  and relative.suffix == ".jsonl")
                if not valid_path or relative in seen:
                    raise ValueError(f"Invalid DNS {split} recipe path: {relative}")
                seen.add(relative)
                self._index_shard(path.parent / relative, shard, ids, limit)
            if not ids:
                raise ValueError(f"Empty DNS {split} split")
            self.splits[split] = tuple(ids)

    def _index_shard(self, path, shard, ids, limit):
        payload = path.read_bytes()
        _check_digest(sha256(payload).hexdigest(), shard["sha256"], shard["path"])
        rows = _array_rows(payload) if self.format == FORMAT else _jsonl_rows(payload)
        count = 0
        for count, (offset, row, recipe) in enumerate(rows, 1):
            if limit is not None and len(ids) >= limit:
                continue
            if recipe is None:
                recipe = json.loads(row)
            if not isinstance(recipe, dict):
                raise ValueError(f"Expected a DNS case object in {path}")
            row_hash = sha256(row).digest()
            if self.format == LEGACY_FORMAT:
                case_id = row_hash.hex()
            else:
                case_id = recipe["case_id"]
                check_digest(case_id)
            if case_id in self._locations:
                raise ValueError(f"Repeated DNS case {case_id}")
            mix = self._decode(recipe)
            self._locations[case_id] = (path, offset, len(row), row_hash)
            self.lengths[case_id] = mix.frames
            self._inputs[case_id] = tuple(sorted({
                p.source.relative_path for signal in (mix.speech, mix.noise)
                for p in signal if isinstance(p, SourceSpan)
            }))
            ids.append(case_id)
        if type(shard["cases"]) is not int or count < 1 or count != shard["cases"]:
            raise ValueError(f"Wrong DNS case count for {shard['path']}")

    def input_ids(self, case_id):
        return self._inputs[case_id]

    def recipe(self, case_id):
        path, offset, length, expected = self._locations[case_id]
        with path.open("rb") as handle:
            handle.seek(offset)
            row = handle.read(length) if self.format == FORMAT else handle.readline().rstrip(b"\r\n")
        if sha256(row).digest() != expected:
            raise ValueError(f"DNS recipe does not match case {case_id}")
        return json.loads(row)

    def _decode(self, row):
        if self.format == LEGACY_FORMAT:
            return legacy_mix(row, self.sources)
        if row.keys() != {"case_id", "speech", "noise", "snr_db", "target_level_dbfs"}:
            raise ValueError("Invalid DNS recipe fields")
        return MixRecipe(_signal(row["speech"], self.sources["speech"]),
                         _signal(row["noise"], self.sources["noise"]),
                         row["snr_db"], row["target_level_dbfs"])

    def mix(self, case_id):
        return self._decode(self.recipe(case_id))
