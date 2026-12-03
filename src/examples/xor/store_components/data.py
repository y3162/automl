"""Register the bundled CSV or an inline XOR recipe through the writer."""

from functools import cached_property
from hashlib import sha256
from pathlib import Path

from automl import runtime
from automl.dataset.catalog import check_digest, json_bytes
from automl.transform import Identity as _Identity

from ..components import data as _data


class _Dataset:
    @cached_property
    def _registered(self):
        version, splits = self._load()
        runtime.register_version("dataset", version)
        return version["version_id"], splits

    def open_split(self, split):
        version_id, splits = self._registered
        if split not in splits:
            raise ValueError(f"unknown XOR split: {split}")
        return version_id, splits[split]


class CsvDataset(_Dataset):
    def __init__(self, settings):
        path = settings.get("path", "src/examples/xor/samples.csv")
        if not isinstance(path, str) or settings.keys() - {"path", "sha256"}:
            raise ValueError("XOR CSV requires a project-relative path and optional sha256")
        self.path = Path(path)
        if (self.path.is_absolute() or ".." in self.path.parts
                or not self.path.parts or self.path.parts[0] not in {"src", "recipes"}):
            raise ValueError("XOR CSV must be a frozen project file under src/ or recipes/")
        self.expected = settings.get("sha256")
        if self.expected is not None:
            check_digest(self.expected)

    def _load(self):
        payload, digest = _data._snapshot(self.path, self.expected)
        locations, splits = _data._scan(payload)
        samples = []
        rows = {}
        for split, sample_ids in splits.items():
            rows[split] = []
            for sample_id in sample_ids:
                content = payload[locations[sample_id]]
                samples.append({"sample_id": sample_id, "split": split, "content": content, "sample_inputs": []})
                rows[split].append(_data._sample(content))
        return {
            "version_id": f"xor-csv-v1/{digest}",
            "kind": "bytes",
            "version_inputs": [],
            "samples": samples,
        }, rows


class InlineDataset(_Dataset):
    def __init__(self, settings):
        self.splits = _data.InlineDataset.resolve_settings(settings, Path.cwd())["splits"]

    def _load(self):
        digest = sha256(json_bytes(self.splits)).hexdigest()
        inline = _data.InlineVersion(self.splits)
        rows = {split: list(inline.iter_samples(split=split)) for split in self.splits}
        return {
            "version_id": f"xor-inline-v1/{digest}",
            "kind": "recipe",
            "recipe": {"generator": "split rows in configured order", "splits": self.splits},
            "criteria": {"encoding": "sorted-key JSON with ASCII escapes and final LF", "sha256": digest},
            "version_inputs": [],
            "samples": [
                {"sample_id": sample.sample_id, "split": split, "digest": None, "sample_inputs": []}
                for split, samples in rows.items() for sample in samples
            ],
        }, rows


class ScaleFeatures(_data.ScaleFeatures):
    def __init__(self, settings):
        super().__init__(**_data.ScaleFeatures.resolve_settings(settings, Path.cwd()))


class Identity(_Identity):
    def __init__(self, settings):
        if settings:
            raise ValueError("XOR Identity takes an empty settings object")
