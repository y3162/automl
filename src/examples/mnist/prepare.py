"""Validate the four external IDX files and publish their deployment paths."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from automl.paths import sync_path


DEPLOYMENT = Path("data/work/mnist/idx_paths.json")
PARTITIONS = {
    "train": ("train_images", "train_labels"),
    "test": ("test_images", "test_labels"),
}
IDX_ENV = {role: f"MNIST_{role.upper()}" for roles in PARTITIONS.values() for role in roles}
HEIGHT = WIDTH = 28
IMAGE_BYTES = HEIGHT * WIDTH
IMAGE_HEADER = struct.Struct(">4I")
LABEL_HEADER = struct.Struct(">2I")


def read_idx_pair(
    partition: str, images: BinaryIO, labels: BinaryIO, *, pixel_digests: list[bytes] | None = None,
) -> tuple[dict, bytes]:
    """Validate and hash the payloads and the exact headers read from each open file."""
    image_header, label_header = images.read(IMAGE_HEADER.size), labels.read(LABEL_HEADER.size)
    try:
        magic, count, height, width = IMAGE_HEADER.unpack(image_header)
        label_magic, label_count = LABEL_HEADER.unpack(label_header)
    except struct.error as exc:
        raise ValueError(f"Truncated MNIST {partition} IDX header") from exc
    if (magic, height, width) != (2051, HEIGHT, WIDTH) or label_magic != 2049:
        raise ValueError(f"Invalid MNIST {partition} IDX magic number or image dimensions")
    if not count or count != label_count:
        raise ValueError(f"Invalid MNIST {partition} image/label counts: {count} and {label_count}")
    if os.fstat(images.fileno()).st_size != IMAGE_HEADER.size + count * IMAGE_BYTES:
        raise ValueError(f"Wrong MNIST {partition} image file size")
    if os.fstat(labels.fileno()).st_size != LABEL_HEADER.size + count:
        raise ValueError(f"Wrong MNIST {partition} label file size")
    values = labels.read(count + 1)
    if len(values) != count or max(values) > 9:
        raise ValueError(f"Wrong MNIST {partition} label count or digit")

    image_digest = hashlib.sha256(image_header)
    for start in range(0, count, 256):
        size = min(256, count - start) * IMAGE_BYTES
        block = images.read(size)
        if len(block) != size:
            raise ValueError(f"Truncated MNIST {partition} image data")
        image_digest.update(block)
        if pixel_digests is not None:
            view = memoryview(block)
            pixel_digests.extend(hashlib.sha256(view[i:i + IMAGE_BYTES]).digest()
                                 for i in range(0, size, IMAGE_BYTES))
    if images.read(1):
        raise ValueError(f"Wrong MNIST {partition} image file size")

    image_role, label_role = PARTITIONS[partition]
    return {
        image_role: {"count": count, "sha256": image_digest.hexdigest()},
        label_role: {"count": count, "sha256": hashlib.sha256(label_header + values).hexdigest()},
    }, values


def open_idx(path: Path) -> BinaryIO:
    if not path.is_file():
        raise FileNotFoundError(f"Missing MNIST IDX file: {path}")
    return path.open("rb")


def inspect_files(paths: Mapping[str, Path]) -> dict:
    identities = {}
    for partition, (image_role, label_role) in PARTITIONS.items():
        with open_idx(paths[image_role]) as images, open_idx(paths[label_role]) as labels:
            pair, _ = read_idx_pair(partition, images, labels)
        identities.update(pair)
    return identities


def _read_paths(path: Path) -> dict[str, Path]:
    paths = json.loads(path.read_bytes())
    if (not isinstance(paths, dict) or paths.keys() != IDX_ENV.keys()
            or any(not isinstance(value, str) or not Path(value).is_absolute() for value in paths.values())):
        raise ValueError(f"Expected four individually configured MNIST IDX files in {path}")
    return {role: Path(value) for role, value in paths.items()}


def deployed_files(project: Path) -> dict[str, Path]:
    try:
        return _read_paths(project / DEPLOYMENT)
    except FileNotFoundError as exc:
        raise FileNotFoundError("MNIST files are not configured. Run make setup-data CORPUS=mnist") from exc


def setup_data(project: Path, files: Mapping[str, Path]) -> dict[str, int]:
    """Publish one validated, disposable mapping, with no independent index or journal."""
    if not isinstance(files, Mapping) or files.keys() != IDX_ENV.keys():
        raise ValueError(f"Expected a path for each MNIST IDX file ({', '.join(IDX_ENV)})")
    paths = {role: str((project / files[role]).resolve(strict=True)) for role in IDX_ENV}
    destination = project / DEPLOYMENT
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        draft = Path(stream.name)
        try:
            stream.write(json.dumps(paths, sort_keys=True).encode() + b"\n")
            stream.flush()
            # Use the same mapping parser and IDX validation as consumers, before the atomic publication.
            identities = inspect_files(_read_paths(draft))
            os.fsync(stream.fileno())
            os.replace(draft, destination)
            sync_path(destination.parent)
        finally:
            draft.unlink(missing_ok=True)
    return {partition: identities[image_role]["count"] for partition, (image_role, _) in PARTITIONS.items()}
