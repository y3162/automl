"""Versioned 16 kHz waveform pairs and sample-accurate training crops."""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torchaudio.functional import resample

from automl import runtime
from automl.dataset import DatasetVersion, Sample
from automl.dataset.catalog import (
    CatalogDataset, check_digest, check_json_registration, matches_json,
    registered_version, retain_blob, store_path,
)
from automl.dataset.lookup import VerifiedFile
from automl.transform import Transform, TransformResult
from corpora.index import open_corpus

from .catalog import CORPUS_IDS, decode_manifest_row, manifest_rows, relative_asset_path, validate_manifest
from .pair_index import index_path, open_pair_index
from .random import mix_seed
from .voicebank_recipe import open_audio, read_source, render_pair

CORPUS = "data/corpora/voicebank_demand"
MANIFEST = "data/work/asr_guided_se/voicebank28.jsonl"
SNR_RECIPE = Path("recipes/voicebank_demand_snr_shift_v1.jsonl")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_manifest(root):
    with open_corpus(root, "voicebank_demand") as (db, corpus):
        rows = db.execute("""
            SELECT official_subset, utterance_id, clean_relative_path, noisy_relative_path, transcript
            FROM corpora.voicebank_demand WHERE official_subset IN ('trainset_28spk', 'testset')
            ORDER BY official_subset, utterance_id
        """).fetchall()
        if not rows:
            raise ValueError("The VoiceBank index contains no 28-speaker training or test pairs")

        def record(row):
            subset, uid, clean, noisy, transcript = row
            return json.dumps(
                dict(id=uid, split="train" if subset == "trainset_28spk" else "test",
                     clean=clean, noisy=noisy, transcript=transcript,
                     clean_sha256=_digest(corpus / relative_asset_path(clean)),
                     noisy_sha256=_digest(corpus / relative_asset_path(noisy))),
                ensure_ascii=False, sort_keys=True,
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            return _write_manifest(root / MANIFEST, pool.map(record, rows))


def prepare_snr_manifest(root, shift_db, recipe=SNR_RECIPE):
    if not math.isfinite(shift_db):
        raise ValueError("SNR shift must be finite")
    if shift_db == int(shift_db):
        shift_db = int(shift_db)
    label = f"m{abs(shift_db)}" if shift_db < 0 else str(shift_db)
    path = root / "data/work/asr_guided_se" / f"voicebank_{label}db.jsonl"
    with (root / recipe).open(encoding="utf-8") as stream:
        rows = (
            json.dumps(row | {"snr_shift_db": shift_db}, sort_keys=True)
            for row in map(decode_manifest_row, stream)
        )
        return _write_manifest(path, rows)


def _write_manifest(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        try:
            for line in lines:
                tmp.write(line + "\n")
            tmp.flush()
            candidate = Path(tmp.name)
            validate_manifest(candidate, _digest(candidate))
            os.replace(candidate, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return path


def _manifest(root, path, digest):
    if digest:
        check_digest(digest)
        saved = store_path(root) / "inputs" / digest
        if saved.is_file():
            return saved
    return root / path


def _catalog(root):
    return store_path(root) / "datasets/asr_guided_se/catalog.sqlite3"


def _registered_manifest(root, version):
    check_digest(version)
    (lookup_digest,) = registered_version(_catalog(root), version, "index_sha256")
    check_digest(lookup_digest)
    path = store_path(root) / "inputs" / version
    if not path.is_file():
        raise FileNotFoundError(f"Missing registered VoiceBank manifest: {path}")
    return path, lookup_digest


class _Recordings:
    def __init__(self, root, corpus):
        self.root = root.absolute()
        self.corpus = self.root / corpus

    @contextmanager
    def _pair_directory(self):
        if self.corpus == self.root / CORPUS:
            with open_corpus(self.root, "voicebank_demand", retained=True) as (_, directory):
                yield directory
        else:
            try:
                source = self.corpus.resolve(strict=True)
            except FileNotFoundError:
                raise FileNotFoundError(f"Missing audio corpus {self.corpus.relative_to(self.root)}") from None
            yield source

    def _read_pair(self, row):
        tracks = []
        with self._pair_directory() as directory:
            for field in ("clean", "noisy"):
                path = directory / row[field]
                reference = self.corpus.relative_to(self.root) / row[field]
                with open_audio(path, row[field + "_sha256"], reference) as audio:
                    if not audio.frames or audio.channels != 1 or audio.samplerate <= 0:
                        raise ValueError(f"Expected nonempty mono audio in {reference}")
                    values = audio.read(dtype="float32")
                    if len(values) != audio.frames:
                        raise ValueError(f"Incomplete audio in {reference}")
                    tracks.append((values, audio.samplerate))
        lengths = [(len(values) * 16000 + rate - 1) // rate for values, rate in tracks]
        if lengths[0] != lengths[1]:
            raise ValueError(f"Waveform lengths differ for {row['id']}")
        return tracks

    def sample(self, row):
        sample_id = row["id"]
        if "sources" in row:
            clean, noisy = render_pair(self.corpus, row)
        else:
            clean, noisy = (resample(torch.from_numpy(values), rate, 16000)
                            for values, rate in self._read_pair(row))
        if clean.shape != noisy.shape:
            raise ValueError(f"Waveform lengths differ for {sample_id}")
        scale = noisy.abs().max() + 1e-9
        return Sample(sample_id, (clean / scale, noisy / scale), {"transcript": row["transcript"]})

    def verify(self, row):
        if "sources" in row:
            for source in row["sources"].values():
                read_source(self.corpus, source)
        else:
            self._read_pair(row)


class PairVersion(DatasetVersion):
    def __init__(self, manifest, index, version, lookup_digest, recordings):
        self.manifest, self.version = manifest, version
        self.index, self.lookup_digest = index, lookup_digest
        self.recordings = recordings
        self._source = VerifiedFile(manifest, version, "VoiceBank manifest")
        with self._source.open():
            self._lookup = open_pair_index(index, manifest, version, lookup_digest)

    def sample_ids(self, split):
        with self._source.open():
            ids = [uid for (uid,) in self._lookup.db.execute(
                "SELECT id FROM samples WHERE split=? ORDER BY ordinal", (split,))]
        if not ids:
            raise ValueError(f"Unknown VoiceBank split: {split!r}")
        return ids

    def get_sample(self, sample_id):
        with self._source.open() as (stream, _):
            location = self._lookup.db.execute("SELECT offset,length FROM samples WHERE id=?", (sample_id,)).fetchone()
            if location is None:
                raise KeyError(sample_id)
            stream.seek(location[0])
            row = decode_manifest_row(stream.read(location[1]).decode("utf-8"))
        if row["id"] != sample_id:
            raise ValueError(f"VoiceBank index disagrees with manifest for {sample_id}")
        return self.recordings.sample(row)

    def iter_samples(self, *, split):
        for uid in self.sample_ids(split):
            yield self.get_sample(uid)


class RecipePairs(DatasetVersion):
    """Use the portable recipe rows in manifest order inside a Store run."""

    def __init__(self, rows, recordings):
        self.rows = {row["id"]: row for row in rows}
        self.recordings = recordings

    def sample_ids(self, split):
        ids = [uid for uid, row in self.rows.items() if row["split"] == split]
        if not ids:
            raise ValueError(f"Unknown VoiceBank split: {split!r}")
        return ids

    def get_sample(self, sample_id):
        return self.recordings.sample(self.rows[sample_id])

    def iter_samples(self, *, split):
        for uid in self.sample_ids(split):
            yield self.get_sample(uid)


def _version_recipe(version_id, rows, corpus_id, generation):
    # Corpus versions cover the source files referenced by this recipe. A file
    # used by several utterances contributes once to its corpus digest.
    assets = {}
    sample_assets = {}
    for row in rows:
        if "sources" in row:
            paths = []
            for source in row["sources"].values():
                _, corpus, *parts = relative_asset_path(source["asset"]).parts
                paths.append((CORPUS_IDS[corpus], "/".join(parts), source["sha256"]))
        else:
            paths = [(corpus_id, row[name], row[name + "_sha256"]) for name in ("clean", "noisy")]
        sample_assets[row["id"]] = set()
        for name, path, digest in paths:
            files = assets.setdefault(name, {})
            if files.setdefault(path, digest) != digest:
                raise ValueError(f"Conflicting checksums for VoiceBank source {name}/{path}")
            sample_assets[row["id"]].add((name, path))

    numbers = {name: i for i, name in enumerate(sorted(assets))}
    version_inputs = []
    for name, ordinal in numbers.items():
        files = json.dumps(assets[name], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        version_inputs.append({"ordinal": ordinal, "kind": "corpus", "corpus_id": name,
                               "corpus_digest": hashlib.sha256(files).hexdigest()})
    return {
        "version_id": version_id, "kind": "recipe",
        "recipe": {"generator": "voicebank-pairs-v1", "generation": generation, "pairs": rows},
        "criteria": {"manifest_sha256": version_id, "source_checksums": "sha256", "sample_rate": 16000},
        "version_inputs": version_inputs,
        "samples": [
            {"sample_id": row["id"], "split": row["split"], "sample_inputs": [
                {"input_ordinal": numbers[name], "external_sample_id": path}
                for name, path in sorted(sample_assets[row["id"]])
            ]} for row in rows
        ],
    }


class VoiceBankPairs(CatalogDataset):
    catalog_reader = "methods.asr_guided_se.v1.catalog.audit_catalog"
    _check_recipe = staticmethod(check_json_registration)

    @classmethod
    def dependencies(cls, name, components, plan):
        return ("soundfile", "duckdb", "torch", "torchaudio")

    @classmethod
    def resolve_settings(cls, settings, root):
        manifest, corpus, expected = cls._settings(settings)
        path = _manifest(root, manifest, expected)
        if not path.is_file():
            raise ValueError(f"Missing {path}. See python -m methods.asr_guided_se.v1.data --help for preparation options")
        digest = _digest(path)
        if expected is not None and expected != digest:
            raise ValueError("Audio manifest checksum mismatch")
        return dict(manifest=manifest, corpus=corpus, sha256=digest)

    @classmethod
    def replay_files(cls, settings, root):
        digest = settings["sha256"]
        return {digest: _manifest(root, settings["manifest"], digest)}

    @staticmethod
    def _settings(settings):
        if set(settings) - {"manifest", "corpus", "sha256"}:
            raise ValueError("Unknown audio dataset settings")
        manifest, corpus = settings.get("manifest", MANIFEST), settings.get("corpus", CORPUS)
        for name, value in (("manifest", manifest), ("corpus", corpus)):
            if (not isinstance(value, str) or not value or "\0" in value
                    or Path(value).is_absolute() or ".." in Path(value).parts):
                raise ValueError(f"VoiceBank {name} requires a project-relative path")
        expected = settings.get("sha256")
        if expected is not None:
            check_digest(expected)
        return Path(manifest).as_posix(), Path(corpus).as_posix(), expected

    @classmethod
    def build(cls, settings, *, root):
        return cls(settings, root=root)

    def __init__(self, settings, *, root=None):
        settings = dict(settings)
        self.recorded_version = settings.pop("version_id", None)
        self.recipe = settings.pop("recipe", None)
        self.shift = settings.pop("snr_shift_db", None)
        self.corpus_id = settings.pop("corpus_id", "voicebank_demand")
        if not isinstance(self.corpus_id, str) or not self.corpus_id:
            raise ValueError("VoiceBank corpus_id must be a nonempty name")
        if self.recorded_version is not None:
            check_digest(self.recorded_version)
            if set(settings) - {"corpus"} or self.recipe is not None or self.shift is not None:
                raise ValueError("VoiceBank version_id requires a corpus path and no manifest generation settings")
        if self.shift is not None:
            if type(self.shift) not in (int, float) or not math.isfinite(self.shift):
                raise ValueError("SNR shift must be finite")
            if self.shift == int(self.shift):
                self.shift = int(self.shift)
            self.recipe = relative_asset_path(str(SNR_RECIPE) if self.recipe is None else self.recipe)
            if "manifest" in settings:
                raise ValueError("Choose a fixed manifest or an SNR shift")
        elif self.recipe is not None:
            raise ValueError("VoiceBank recipe requires snr_shift_db")

        root = Path.cwd() if root is None else Path(root)
        super().__init__(_catalog(root), version=None)
        self.root = root
        self.manifest, self.corpus, self.expected = self._settings(settings)
        self._run_version = None

    def open_for_run(self, component_name):
        if self._run_version is None:
            recordings = _Recordings(self.root, self.corpus)
            if self.recorded_version is not None:
                version_id = self.recorded_version
                saved = runtime.read("version", version_id=version_id).payload
                recipe = saved.get("recipe")
                if (saved["kind"] != "recipe" or not isinstance(recipe, dict)
                        or recipe.get("generator") != "voicebank-pairs-v1"):
                    raise ValueError(f"Version {version_id} is not a VoiceBank pairs recipe")
                rows = recipe["pairs"]
            else:
                path = self.root / self.manifest
                generation = {"manifest": self.manifest}
                if self.shift is not None:
                    path = prepare_snr_manifest(self.root, self.shift, self.recipe)
                    generation = {"recipe": str(self.recipe), "snr_shift_db": self.shift}
                try:
                    checked = self.expected or _digest(path)
                    rows = [row for _, row in manifest_rows(path, checked)]
                except FileNotFoundError:
                    raise FileNotFoundError(f"Missing VoiceBank manifest {path.relative_to(self.root)}") from None
                definition = _version_recipe(checked, rows, self.corpus_id, generation)
                version_id = runtime.register_version(component_name, definition)
            self._run_version = version_id, RecipePairs(rows, recordings)
        return self._run_version

    def _prepare_version(self):
        path = _manifest(self.root, self.manifest, self.expected)
        version = self.expected or _digest(path)
        lookup_digest = validate_manifest(path, version)
        retain_blob(store_path(self.root), version, path)
        return version, ("id TEXT PRIMARY KEY, index_sha256 TEXT NOT NULL", lookup_digest)

    def verify_generated(self, sample_id, regenerated):
        return matches_json(self.get_generated(sample_id), regenerated)

    def open_version(self, version_id):
        path, lookup_digest = _registered_manifest(self.root, version_id)
        index = index_path(store_path(self.root), version_id)
        return PairVersion(path, index, version_id, lookup_digest, _Recordings(self.root, self.corpus))

    @classmethod
    def verify_version(cls, settings, root, version_id):
        _, corpus, _ = cls._settings(settings)
        path, lookup_digest = _registered_manifest(root, version_id)
        if validate_manifest(path, version_id) != lookup_digest:
            raise ValueError(f"VoiceBank registered lookup metadata mismatch: {version_id}")
        recordings = _Recordings(root, corpus)
        for _, row in manifest_rows(path, version_id):
            recordings.verify(row)


@dataclass
class WaveBatch:
    clean: torch.Tensor
    noisy: torch.Tensor
    references: list[torch.Tensor]
    spans: list[tuple[int, int, int, int]]

    @property
    def lengths(self):
        return torch.tensor([s[1] for s in self.spans], device=self.clean.device, dtype=torch.long)


class WaveCrop(Transform):
    """Create a task input batch from an epoch's choices or from recorded spans."""

    reproduction_schema = "wave-crop-v1"

    def __init__(self, window, seed=None):
        settings = window if isinstance(window, dict) and seed is None else {"window": window, "seed": seed}
        values = self.resolve_settings(settings, None)
        self.window, self.seed = values["window"], values["seed"]

    @classmethod
    def resolve_settings(cls, settings, root):
        values = super().resolve_settings(settings, root)
        if type(values["window"]) is not int or values["window"] < 1:
            raise ValueError("window must be a positive integer")
        if type(values["seed"]) is not int or values["seed"] < 0:
            raise ValueError("seed must be a nonnegative integer")
        return values

    def apply(self, data, *, reproduction=None):
        samples, epoch = data
        if reproduction is not None and (not isinstance(reproduction, list) or len(reproduction) != len(samples)):
            raise ValueError("Recorded crop does not match the batch size")
        clean_rows, noisy_rows, references, spans, actual = [], [], [], [], []
        for index, sample in enumerate(samples):
            clean, noisy = sample.data
            full = len(clean)
            if len(noisy) != full:
                raise ValueError("Crop needs aligned inputs")
            latest_start = max(full - self.window, 0)
            content = min(full, self.window)
            if reproduction is None:
                start = mix_seed("crop", self.seed, epoch, sample.sample_id) % (latest_start + 1)
            else:
                supplied = reproduction[index]
                start = supplied.get("start") if isinstance(supplied, dict) else None
                if type(start) is not int or not 0 <= start <= latest_start:
                    raise ValueError(f"Recorded crop start is invalid for {sample.sample_id}")
            conditions = {"start": start, "length": content, "window": self.window, "source_length": full}
            if reproduction is not None and reproduction[index] != conditions:
                raise ValueError(f"Recorded crop lengths are invalid for {sample.sample_id}")
            pad = (0, self.window - content)
            clean_rows.append(torch.nn.functional.pad(clean[start:start + content], pad))
            noisy_rows.append(torch.nn.functional.pad(noisy[start:start + content], pad))
            references.append(clean)
            spans.append((start, content, self.window, full))
            actual.append(conditions)
        return TransformResult(WaveBatch(torch.stack(clean_rows), torch.stack(noisy_rows), references, spans), actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare VoiceBank 28-speaker WAV pairs or an SNR-shift manifest.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--snr-shift-db", type=float, help="add this shift in dB to each utterance's original SNR")
    parser.add_argument("--recipe", type=Path, help=f"SNR-shift recipe JSONL, relative to --root (default: {SNR_RECIPE})")
    args = parser.parse_args()
    if args.snr_shift_db is not None:
        print(prepare_snr_manifest(args.root, args.snr_shift_db, args.recipe or SNR_RECIPE))
    elif args.recipe is not None:
        parser.error("--recipe requires --snr-shift-db")
    else:
        print(prepare_manifest(args.root))
