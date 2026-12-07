"""Read and validate the portable VoiceBank manifest without loading audio libraries."""

import hashlib
import json
import math
from pathlib import PurePosixPath

from automl.dataset.catalog import audit_json_references, check_digest, json_bytes

# Recipe paths are relative to one of the four source corpora used by render_pair.
CORPUS_IDS = {"VCTK": "vctk_0_80", "DEMAND48": "demand_48khz", "Babble": "babble", "SSN": "ssn"}


def relative_asset_path(name):
    if not isinstance(name, str) or "\0" in name:
        raise ValueError(f"Invalid VoiceBank asset path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Invalid VoiceBank asset path: {name}")
    return path


def _check_pair(row):
    if "sources" not in row:
        for field in ("clean", "noisy"):
            relative_asset_path(row[field])
            check_digest(row[field + "_sha256"])
        return
    if set(row["sources"]) != {"speech", "noise"}:
        raise ValueError("VoiceBank recipe requires speech and noise sources")
    speech, noise = (row["sources"][name] for name in ("speech", "noise"))
    for source in (speech, noise):
        path = relative_asset_path(source["asset"])
        if len(path.parts) < 3 or path.parts[0] != "corpora" or path.parts[1] not in CORPUS_IDS:
            raise ValueError(f"Invalid VoiceBank recipe asset: {path}")
        check_digest(source["sha256"])
        if (any(type(source[k]) is not int for k in ("start", "end", "channel"))
                or not 0 <= source["start"] < source["end"] or source["channel"] < 0):
            raise ValueError(f"Invalid VoiceBank recipe span: {path}")
    gains = [row[k] for k in ("clean_gain", "clean_scale", "noise_gain", "snr_shift_db")]
    if (speech["end"] - speech["start"] != noise["end"] - noise["start"] or
            not all(type(g) in (int, float) and math.isfinite(g) for g in gains)):
        raise ValueError(f"Inconsistent VoiceBank source spans or gains: {row['id']}")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def decode_manifest_row(line):
    return json.loads(line, object_pairs_hook=_unique_keys)


def check_manifest_row(row, seen):
    """Check one pair and its identity within the manifest."""
    uid, split = row["id"], row["split"]
    if any(not isinstance(value, str) or not value.strip() for value in (uid, split)):
        raise ValueError("VoiceBank id and split must be nonempty strings")
    if uid in seen:
        raise ValueError(f"Duplicate VoiceBank sample ID {uid!r}")
    if not isinstance(row["transcript"], str):
        raise ValueError("VoiceBank transcript must be a string")
    _check_pair(row)
    seen.add(uid)
    return uid, split


def checked_manifest_rows(lines, label, checksum):
    """Yield and hash structurally valid JSONL rows in input order."""
    seen = set()
    offset = 0
    for ordinal, line in enumerate(lines):
        try:
            row = decode_manifest_row(line.decode("utf-8"))
            uid, split = check_manifest_row(row, seen)
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise ValueError(f"Invalid VoiceBank manifest {label} line {ordinal + 1}: {exc}") from exc
        checksum.update(line)
        yield (ordinal, uid, split, offset, len(line)), row
        offset += len(line)
    if not seen:
        raise ValueError(f"Empty VoiceBank manifest: {label}")


def manifest_rows(path, version):
    """Yield (index columns, metadata) in JSONL order. Exhaust to verify the digest."""
    check_digest(version)
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        yield from checked_manifest_rows(stream, version, checksum)
    if checksum.hexdigest() != version:
        raise ValueError(f"VoiceBank manifest checksum mismatch: {version}")


def index_digest(rows):
    """Attest just the lookup fields, independently of SQLite's binary file format."""
    digest = hashlib.sha256()
    for fields in rows:
        digest.update(json_bytes(fields))
    return digest.hexdigest()


def validate_manifest(path, version):
    """Verify the fixed manifest and return its lookup field digest."""
    return index_digest(key for key, _ in manifest_rows(path, version))


def audit_catalog(store, db):
    audit_json_references(db)
    versions = {}
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
        return versions
    for version, expected_index in db.execute("SELECT id,index_sha256 FROM versions"):
        samples = set()

        def fields():
            for key, _ in manifest_rows(store / "inputs" / version, version):
                samples.add(key[1])
                yield key

        if index_digest(fields()) != expected_index:
            raise ValueError(f"VoiceBank lookup metadata mismatch: {version}")
        versions[version] = samples
    return versions
