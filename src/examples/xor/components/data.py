"""Versioned XOR inputs, binary labels, fixed splits and feature scaling."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from automl.dataset import DatasetVersion, Sample
from automl.dataset.catalog import registered_version, retain_blob
from automl.transform import Transform, TransformResult

from .catalog import CatalogDataset, audit_recipes, check_digest, json_bytes, store_path


def _sample(line: bytes) -> Sample:
    try:
        sample_id, x, y, label = next(csv.reader([line.decode("utf-8")], strict=True))
        if not sample_id.isascii() or not sample_id.isdecimal() or str(int(sample_id)) != sample_id:
            raise ValueError("sample ID must be a canonical nonnegative integer")
        if label not in ("0", "1"):
            raise ValueError("expected a binary label")
        features = (float(x), float(y))
        if not all(math.isfinite(value) for value in features):
            raise ValueError("expected finite coordinates")
    except (ValueError, UnicodeError, csv.Error, StopIteration) as exc:
        raise ValueError(f"invalid XOR CSV row: {exc}") from exc
    return Sample(sample_id, features, {"label": int(label)})


def _snapshot(path: Path, expected: str | None) -> tuple[bytes, str]:
    """Acquire immutable bytes whose digest and decoded rows cannot diverge."""
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"XOR CSV checksum mismatch: {path}")
    return payload, digest


def _scan(payload: bytes) -> tuple[dict[str, slice], dict[str, list[str]]]:
    """Validate the CSV and derive row locations and split order from its bytes."""
    locations = {}
    splits = {"train": [], "validation": [], "test": []}
    with BytesIO(payload) as stream:
        header = stream.readline()
        if header.rstrip(b"\r\n") != b"sample_id,x1,x2,label":
            raise ValueError("expected XOR CSV header sample_id,x1,x2,label")
        offset = len(header)
        for line in stream:
            sample_id = _sample(line).sample_id
            if sample_id in locations:
                raise ValueError(f"duplicate XOR sample ID {sample_id}")
            # Each block is a quadrant of the fixture. IDs keep their split across revisions.
            position = int(sample_id) % 128
            split = "train" if position < 80 else "validation" if position < 104 else "test"
            end = offset + len(line)
            locations[sample_id] = slice(offset, end)
            splits[split].append(sample_id)
            offset = end
    return locations, splits


def _indexed_sample(payload: bytes, location: slice, sample_id: str) -> Sample:
    sample = _sample(payload[location])
    if sample.sample_id != sample_id:
        raise ValueError(f"XOR index mismatch for {sample_id}")
    return sample


class CsvVersion(DatasetVersion):
    def __init__(self, raw: Path, version: str):
        self.version = version
        self.raw = raw
        payload, _ = _snapshot(raw, version)
        self._locations, self._splits = _scan(payload)

    def get_sample(self, sample_id: str) -> Sample:
        payload, _ = _snapshot(self.raw, self.version)
        return _indexed_sample(payload, self._locations[sample_id], sample_id)

    def iter_samples(self, *, split: str) -> Iterator[Sample]:
        if split not in self._splits:
            raise ValueError(f"unknown XOR split: {split}")
        payload, _ = _snapshot(self.raw, self.version)
        for sample_id in self._splits[split]:
            yield _indexed_sample(payload, self._locations[sample_id], sample_id)


class CsvDataset(CatalogDataset):
    catalog_reader = "examples.xor.components.data.audit_csv"

    @classmethod
    def verify_version(cls, settings: dict, root: Path, version_id: str) -> None:
        """Verify the published registration and the retained CSV's readability."""
        cls.build(settings, root=root).open_version(version_id)

    @classmethod
    def replay_files(cls, settings: dict, root: Path) -> dict[str, Path]:
        digest = settings["sha256"]
        check_digest(digest)
        retained = store_path(root) / "inputs" / digest
        return {digest: retained if retained.is_file() else root / settings["path"]}

    @classmethod
    def resolve_settings(cls, settings: dict, root: Path) -> dict:
        path = settings.get("path")
        if (settings.keys() - {"path", "sha256"} or not isinstance(path, str) or not path
                or Path(path).is_absolute() or ".." in Path(path).parts):
            raise ValueError("XOR CSV requires a project-relative path and optional sha256")
        specified = settings.get("sha256")
        candidate = root / path if specified is None else cls.replay_files(settings, root)[specified]
        payload, digest = _snapshot(candidate, specified)
        _scan(payload)
        return {"path": path, "sha256": digest}

    @classmethod
    def build(cls, settings: dict, *, root: Path) -> CsvDataset:
        store = store_path(root)
        instance = cls(store / "datasets" / "xor" / "csv.sqlite3")
        instance.store = store
        instance.root = root
        instance.settings = settings
        return instance

    def _prepare_version(self):
        resolved = type(self).resolve_settings(self.settings, self.root)
        digest = resolved["sha256"]
        retain_blob(self.store, digest, self.root / resolved["path"])
        return digest, ()

    def open_version(self, version_id: str) -> CsvVersion:
        check_digest(version_id)
        registered_version(self.catalog, version_id)
        return CsvVersion(self.store / "inputs" / version_id, version_id)


class InlineVersion(DatasetVersion):
    def __init__(self, splits: dict):
        self._splits = splits

    @staticmethod
    def _sample(sample_id: str, row: list) -> Sample:
        x, y, label = row
        return Sample(sample_id, (x, y), {"label": label})

    def get_sample(self, sample_id: str) -> Sample:
        split, sep, position = sample_id.rpartition("/")
        if not sep or not position.isascii() or not position.isdecimal():
            raise KeyError(sample_id)
        i = int(position)
        if str(i) != position or split not in self._splits or i >= len(self._splits[split]):
            raise KeyError(sample_id)
        return self._sample(sample_id, self._splits[split][i])

    def iter_samples(self, *, split: str) -> Iterator[Sample]:
        if split not in self._splits:
            raise ValueError(f"unknown XOR split: {split}")
        for i, row in enumerate(self._splits[split]):
            yield self._sample(f"{split}/{i}", row)


class InlineDataset(CatalogDataset):
    catalog_reader = "examples.xor.components.data.audit_inline"

    @classmethod
    def _read_splits(cls, catalog: Path, version_id: str) -> dict:
        check_digest(version_id)
        payload, = registered_version(catalog, version_id, "splits")
        if hashlib.sha256(payload).hexdigest() != version_id:
            raise ValueError(f"inline XOR data checksum mismatch: {version_id}")
        splits = json.loads(payload)
        cls.resolve_settings({"splits": splits}, catalog.parent)
        return splits

    @classmethod
    def verify_version(cls, settings: dict, root: Path, version_id: str) -> None:
        cls._read_splits(store_path(root) / "datasets" / "xor" / "inline.sqlite3", version_id)

    @classmethod
    def resolve_settings(cls, settings: dict, root: Path) -> dict:
        splits = settings.get("splits")
        if settings.keys() != {"splits"} or not isinstance(splits, dict) or not splits:
            raise ValueError("inline XOR data requires a splits mapping")
        for split, rows in splits.items():
            if not isinstance(split, str) or not split or not isinstance(rows, list):
                raise ValueError("each named XOR split must contain a list of rows")
            for i, row in enumerate(rows):
                if (not isinstance(row, list) or len(row) != 3
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in row[:2])
                        or type(row[2]) is not int or row[2] not in (0, 1)):
                    raise ValueError(f"invalid XOR sample {split}/{i}: expected [x1, x2, binary label]")
        return settings

    @classmethod
    def build(cls, settings: dict, *, root: Path) -> InlineDataset:
        store = store_path(root)
        instance = cls(store / "datasets" / "xor" / "inline.sqlite3")
        instance.store = store
        instance.root = root
        instance.settings = settings
        return instance

    def _prepare_version(self):
        payload = json_bytes(type(self).resolve_settings(self.settings, self.root)["splits"])
        version = hashlib.sha256(payload).hexdigest()
        return version, ("id TEXT PRIMARY KEY, splits BLOB NOT NULL", payload)

    def open_version(self, version_id: str) -> InlineVersion:
        return InlineVersion(self._read_splits(self.catalog, version_id))


class ScaleFeatures(Transform):
    def __init__(self, scale: float = 0.5) -> None:
        self.scale = scale

    @classmethod
    def resolve_settings(cls, settings: dict, root: Path) -> dict:
        resolved = super().resolve_settings(settings, root)
        scale = resolved["scale"]
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale == 0:
            raise ValueError("scale must be finite and nonzero")
        return resolved

    def apply(self, data: Any, *, reproduction: Any = None) -> TransformResult:
        applied = {"scale": self.scale}
        if reproduction is not None and reproduction != applied:
            raise ValueError("scale differs from the recorded reproduction conditions")
        return TransformResult(np.asarray(data, dtype=float) * self.scale, applied)


def audit_csv(store, db):
    versions = {}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
        for (version,) in db.execute("SELECT id FROM versions"):
            check_digest(version)
            payload, _ = _snapshot(store / "inputs" / version, version)
            locations, _ = _scan(payload)
            versions[version] = payload, locations

    def get_input(version, uid):
        payload, locations = versions[version]
        return _indexed_sample(payload, locations[uid], uid)

    audit_recipes(store, db, get_input)
    return versions


def audit_inline(store, db):
    versions = {}
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
        for version, payload in db.execute("SELECT id,splits FROM versions"):
            if hashlib.sha256(payload).hexdigest() != version:
                raise ValueError(f"Inline dataset checksum mismatch: {version}")
            splits = json.loads(payload)
            InlineDataset.resolve_settings({"splits": splits}, store)
            versions[version] = InlineVersion(splits)
    audit_recipes(store, db, lambda version, uid: versions[version].get_sample(uid))
    return versions
