"""Publish the fixed DNS recipe and open its audio for a Store run."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from automl import runtime
from automl.dataset.catalog import check_digest
from automl.experiment.state import json_bytes

from ._dns_recipes import DEFAULT_RECIPE
from .data import DNSData


_SPLITS = ("train", "valid")
_DATA_SETTINGS = {
    "seed", "chunk_length", "shift_ratio", "num_samples_per_epoch",
    "num_cache_chunks", "recipe_world_size", "train_limit", "valid_limit",
}


class DNSDataset:
    def __init__(self, settings):
        recipe_keys = {"recipe_path", "recipe_sha256"}
        snapshot_keys = {"snapshot_corpus_id", "snapshot_hash"}
        unknown = settings.keys() - _DATA_SETTINGS - recipe_keys - snapshot_keys - {"corpus_id"}
        if unknown:
            raise ValueError(f"unknown TF-Locoformer dataset settings: {sorted(unknown)}")
        self.corpus_id = settings.get("corpus_id", "dns_challenge_2020")
        if not isinstance(self.corpus_id, str) or not self.corpus_id:
            raise ValueError("corpus_id must be a nonempty corpus ID")
        self.recipe_path = None
        self.snapshot_corpus_id = None
        if settings.keys() & snapshot_keys:
            if settings.keys() & recipe_keys:
                raise ValueError("Select either a bundled recipe or an external snapshot")
            self.snapshot_corpus_id = settings.get("snapshot_corpus_id", "tf_locoformer_dns_snapshot")
            if not isinstance(self.snapshot_corpus_id, str) or not self.snapshot_corpus_id:
                raise ValueError("snapshot_corpus_id must be a nonempty corpus ID")
            self.expected_hash = settings.get("snapshot_hash")
        else:
            self.recipe_path = Path(settings.get("recipe_path", DEFAULT_RECIPE))
            if (self.recipe_path.parts[:1] != ("recipes",) or ".." in self.recipe_path.parts
                    or self.recipe_path.suffix != ".json"):
                raise ValueError("recipe_path must be a JSON manifest under the frozen recipes/ directory")
            self.expected_hash = settings.get("recipe_sha256")
        if self.expected_hash is not None:
            check_digest(self.expected_hash)
        self.data_settings = {name: settings[name] for name in settings.keys() & _DATA_SETTINGS}

    @contextmanager
    def open(self, version_id=None):
        """Register the selected recipe, or check and reopen the requested version."""
        data = DNSData(
            self.recipe_path if self.recipe_path is not None else runtime.external_corpus(self.snapshot_corpus_id),
            runtime.external_corpus(self.corpus_id),
            **self.data_settings,
        )
        try:
            if self.expected_hash is not None and data.snapshot_hash != self.expected_hash:
                raise ValueError(
                    f"TF-Locoformer recipe hash {data.snapshot_hash} differs from {self.expected_hash}"
                )
            metadata = self._version_metadata(data)
            digest = sha256(json_bytes(metadata)).hexdigest()
            actual_id = f"tf-locoformer-dns-v1/{digest}"
            if version_id is None:
                runtime.register_version("dataset", {
                    "version_id": actual_id,
                    **metadata,
                    "samples": [
                        {
                            "sample_id": sample_id,
                            "split": split,
                            "sample_inputs": [{"input_ordinal": 0, "external_sample_id": item}
                                              for item in data.input_ids(sample_id)],
                        }
                        for split in _SPLITS
                        for sample_id in data.sample_ids(split)
                    ],
                })
            elif actual_id != version_id:
                raise ValueError(f"TF-Locoformer expected dataset version {version_id}, found {actual_id}")
            else:
                self._verify_registered_version(version_id, metadata, data)
            yield actual_id, data
        finally:
            data.close()

    def _version_metadata(self, data):
        if self.recipe_path is not None:
            source = {"generator": "TF-Locoformer DNS on-demand reconstruction", "format": data.recipe_format,
                      "path": self.recipe_path.as_posix()}
            recipe_hash = {"recipe_sha256": data.snapshot_hash}
            inputs = []
        else:
            # Keep the version ID and sample references of existing external-snapshot runs.
            source = {"generator": "audio-db DNS on-demand reconstruction",
                      "snapshot_format": "reproduction_snapshot_v1"}
            recipe_hash = {"snapshot_hash": data.snapshot_hash}
            inputs = [{"ordinal": 0, "kind": "corpus", "corpus_id": self.snapshot_corpus_id,
                       "corpus_digest": data.snapshot_hash}]
        inputs.append({"ordinal": len(inputs), "kind": "corpus", "corpus_id": self.corpus_id,
                       "corpus_digest": data.corpus_digest})
        return {
            "kind": "recipe",
            "recipe": {
                **source,
                "dataset": data.dataset_name,
                "renderer": data.renderer,
                "sample_rate": data.sample_rate,
                "train_limit": self.data_settings.get("train_limit"),
                "valid_limit": self.data_settings.get("valid_limit"),
            },
            "criteria": {
                "comparison": "sha256",
                **recipe_hash,
                "asset_table_sha256": data.corpus_digest,
            },
            "version_inputs": inputs,
        }

    @staticmethod
    def _verify_registered_version(version_id, metadata, data):
        registered = runtime.read(record="version", version_id=version_id).payload
        inputs = [
            {"version_id": version_id, "input_version_id": None, **item}
            for item in metadata["version_inputs"]
        ]
        if (
            any(registered.get(key) != metadata[key] for key in ("kind", "recipe", "criteria"))
            or registered["version_inputs"] != inputs
        ):
            raise ValueError(f"TF-Locoformer registered recipe differs from dataset version {version_id}")
        splits = {sample_id: split for split in _SPLITS for sample_id in data.sample_ids(split)}
        for sample in registered["samples"]:
            sample_id = sample["sample_id"]
            if (
                sample["split"] != splits.pop(sample_id, None)
                or sample["digest"] is not None
                or sample["sample_inputs"] != [
                    {"version_id": version_id, "sample_id": sample_id,
                     "input_ordinal": 0, "external_sample_id": item}
                    for item in data.input_ids(sample_id)
                ]
            ):
                raise ValueError(f"TF-Locoformer registered case {sample_id!r} differs from {version_id}")
        if splits:
            raise ValueError(f"TF-Locoformer registered case set is incomplete for {version_id}")
