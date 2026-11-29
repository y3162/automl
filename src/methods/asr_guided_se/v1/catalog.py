"""Check portable VoiceBank manifests without loading recognizers or external audio."""

import hashlib
import json
import math
from pathlib import PurePosixPath

from automl.dataset.catalog import check_digest


def registered_versions(db):
    # Early catalogs persisted the manifest ID only in version requests.
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
        return {v for (v,) in db.execute("SELECT id FROM versions")}
    return {v for (v,) in db.execute("SELECT DISTINCT version FROM requests")}


def _relative_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Invalid VoiceBank asset path: {name}")
    return path


def _check_pair(row):
    if "sources" not in row:
        for field in ("clean", "noisy"):
            _relative_path(row[field])
            check_digest(row[field + "_sha256"])
        return
    speech, noise = (row["sources"][name] for name in ("speech", "noise"))
    for source in (speech, noise):
        path = _relative_path(source["asset"])
        if path.parts[0] != "corpora" or len(path.parts) < 3:
            raise ValueError(f"Invalid VoiceBank recipe asset: {path}")
        check_digest(source["sha256"])
        if (any(type(source[k]) is not int for k in ("start", "end", "channel"))
                or not 0 <= source["start"] < source["end"] or source["channel"] < 0):
            raise ValueError(f"Invalid VoiceBank recipe span: {path}")
    if (speech["end"] - speech["start"] != noise["end"] - noise["start"] or
            not all(math.isfinite(row[k]) for k in ("clean_gain", "clean_scale", "noise_gain", "snr_shift_db"))):
        raise ValueError(f"Inconsistent VoiceBank source spans or gains: {row['id']}")


def audit_catalog(store, db):
    versions = {}
    for version in registered_versions(db):
        check_digest(version)
        path = store / "inputs" / version
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != version:
                raise ValueError(f"VoiceBank manifest checksum mismatch: {version}")
        samples = set()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["id"] in samples or not row["id"] or row["split"] not in {"train", "test"}:
                raise ValueError(f"Invalid VoiceBank utterance in {version}")
            samples.add(row["id"])
            _check_pair(row)
        if not samples:
            raise ValueError(f"Empty VoiceBank manifest: {version}")
        versions[version] = samples
    return versions
