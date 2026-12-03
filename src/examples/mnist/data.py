"""Versioned MNIST splits backed by four external IDX files."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from weakref import finalize

import numpy as np

from automl.dataset import DatasetVersion, Sample
from automl.dataset.catalog import (
    CatalogDataset, audit_json_references, check_digest, check_json_registration, json_bytes,
    matches_json, registered_version, store_path,
)

from .prepare import (
    HEIGHT, IDX_ENV, IMAGE_BYTES, IMAGE_HEADER, PARTITIONS, WIDTH, deployed_files, inspect_files, open_idx,
    read_idx_pair,
)


def _check_identities(files: dict) -> None:
    if not isinstance(files, dict) or files.keys() != IDX_ENV.keys():
        raise ValueError("MNIST requires identities for exactly four IDX files")
    for role, identity in files.items():
        if not isinstance(identity, dict) or identity.keys() != {"count", "sha256"}:
            raise ValueError(f"Invalid MNIST identity: {role}")
        count = identity["count"]
        if type(count) is not int or not 0 < count <= 0xffffffff:
            raise ValueError(f"Invalid MNIST sample count: {role}/{count}")
        check_digest(identity["sha256"])
    for partition, (image_role, label_role) in PARTITIONS.items():
        if files[image_role]["count"] != files[label_role]["count"]:
            raise ValueError(f"MNIST recorded image/label counts differ: {partition}")


def _check_validation_size(files: dict, size: int) -> None:
    if type(size) is not int or not 0 < size < files["train_images"]["count"]:
        raise ValueError("MNIST validation_size must leave nonempty training and validation splits")


def _compare(expected: dict, observed: dict) -> None:
    for role, identity in observed.items():
        if expected[role] != identity:
            raise ValueError(f"MNIST IDX checksum mismatch: {role}")


def _version(files: dict, validation_size: int) -> str:
    return hashlib.sha256(json_bytes({"idx_files": files, "validation_size": validation_size})).hexdigest()


def _catalog(store: Path) -> Path:
    # The earlier catalog schema remains bound to its compatible frozen reader.
    return store / "datasets/mnist/idx.sqlite3"


class MnistVersion(DatasetVersion):
    def __init__(self, paths: dict[str, Path], files: dict | None, validation_size: int):
        self.images = {}
        self.labels = {}
        self.pixel_digests = {}
        self.files = {}
        with ExitStack() as opened:
            for partition, (image_role, label_role) in PARTITIONS.items():
                images = opened.enter_context(open_idx(paths[image_role]))
                digests = []
                with open_idx(paths[label_role]) as labels:
                    observed, values = read_idx_pair(partition, images, labels, pixel_digests=digests)
                if files is not None:
                    _compare(files, observed)
                self.files.update(observed)
                self.images[partition] = images
                self.labels[partition] = values
                self.pixel_digests[partition] = digests
            _check_validation_size(self.files, validation_size)
            self._close_files = finalize(self, opened.pop_all().close)
        train_count = len(self.labels["train"])
        split_at = train_count - validation_size
        self.partitions = {
            "train": ("train", 0, split_at),
            "validation": ("train", split_at, train_count),
            "test": ("test", 0, len(self.labels["test"])),
        }

    def close(self):
        self._close_files()

    def _sample(self, partition: str, idx: int) -> Sample:
        # pread returns the exact bytes checked against this version's row digest and used below.
        offset = IMAGE_HEADER.size + idx * IMAGE_BYTES
        raw = os.pread(self.images[partition].fileno(), IMAGE_BYTES, offset)
        if hashlib.sha256(raw).digest() != self.pixel_digests[partition][idx]:
            raise ValueError(f"MNIST pixels changed after opening the version: {partition}/{idx}")
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(1, HEIGHT, WIDTH).astype(np.float32) / np.float32(255)
        return Sample(f"{partition}/{idx}", pixels, {"label": self.labels[partition][idx]})

    def iter_samples(self, *, split: str) -> Iterator[Sample]:
        if split not in self.partitions:
            raise ValueError(f"Undefined MNIST split: {split!r}")
        partition, begin, end = self.partitions[split]
        for idx in range(begin, end):
            yield self._sample(partition, idx)

    def get_sample(self, sample_id: str) -> Sample:
        partition, _, suffix = sample_id.partition("/")
        if partition not in PARTITIONS or not suffix.isascii() or not suffix.isdecimal():
            raise KeyError(sample_id)
        count = len(self.labels[partition])
        if len(suffix) > len(str(count)):
            raise KeyError(sample_id)
        idx = int(suffix)
        if idx >= count or str(idx) != suffix:
            raise KeyError(sample_id)
        return self._sample(partition, idx)


class MnistDataset(CatalogDataset):
    catalog_reader = "examples.mnist.data.audit_catalog"
    _check_recipe = staticmethod(check_json_registration)

    @classmethod
    def dependencies(cls, name, components, plan):
        return ("numpy",)

    @classmethod
    def resolve_settings(cls, settings: dict, root: Path) -> dict:
        if settings.keys() - {"idx_files", "validation_size"}:
            raise ValueError("MNIST settings accept validation_size and recorded IDX identities")
        files = inspect_files(deployed_files(root))
        if "idx_files" in settings:
            _check_identities(settings["idx_files"])
            _compare(settings["idx_files"], files)
        size = settings.get("validation_size", 5000)
        _check_validation_size(files, size)
        return {"idx_files": files, "validation_size": size}

    @classmethod
    def build(cls, settings: dict, *, root: Path) -> MnistDataset:
        instance = cls(_catalog(store_path(root)))
        instance.root = root
        instance.settings = dict(settings)
        return instance

    def _prepare_version(self):
        settings = self.resolve_settings(self.settings, self.root)
        files, size = settings["idx_files"], settings["validation_size"]
        schema = "id TEXT PRIMARY KEY, idx_files BLOB NOT NULL, validation_size INTEGER NOT NULL"
        return _version(files, size), (schema, json_bytes(files), size)

    def verify_generated(self, sample_id, regenerated):
        return matches_json(self.get_generated(sample_id), regenerated)

    @staticmethod
    def _read_version(catalog: Path, version_id: str) -> tuple[dict, int]:
        check_digest(version_id)
        record = registered_version(catalog, version_id, columns="idx_files,validation_size")
        return _registered_files(version_id, *record)

    def open_version(self, version_id: str) -> MnistVersion:
        files, size = self._read_version(self.catalog, version_id)
        return MnistVersion(deployed_files(self.root), files, size)

    @classmethod
    def verify_version(cls, settings: dict, root: Path, version_id: str) -> None:
        files, _ = cls._read_version(_catalog(store_path(root)), version_id)
        _compare(files, inspect_files(deployed_files(root)))


def _registered_files(version, payload, size):
    files = json.loads(payload)
    _check_identities(files)
    _check_validation_size(files, size)
    if _version(files, size) != version:
        raise ValueError(f"MNIST dataset version checksum mismatch: {version}")
    if payload != json_bytes(files):
        raise ValueError(f"Invalid MNIST catalog encoding: {version}")
    return files, size


def audit_catalog(_store, db):
    audit_json_references(db)
    versions = {}
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='versions'").fetchone():
        return versions
    for version, payload, size in db.execute("SELECT id,idx_files,validation_size FROM versions"):
        _registered_files(version, payload, size)
        versions[version] = None
    return versions
