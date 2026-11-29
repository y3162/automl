"""Versioned 16 kHz waveform pairs and sample-accurate training crops."""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import soundfile as sf
import torch
from torchaudio.functional import resample

from automl.dataset import DatasetVersion, Sample
from corpora.index import open_corpus
from automl.dataset.catalog import CatalogDataset, check_digest, matches_json, retain_blob, store_path

from .random import mix_seed
from .voicebank_recipe import render_pair, source_path, source_roots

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
        return json.dumps(dict(id=uid, split="train" if subset == "trainset_28spk" else "test",
                               clean=clean, noisy=noisy, transcript=transcript,
                               clean_sha256=_digest(corpus / clean), noisy_sha256=_digest(corpus / noisy)),
                          ensure_ascii=False, sort_keys=True)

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
            for row in map(json.loads, stream)
        )
        return _write_manifest(path, rows)


def _write_manifest(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        try:
            for line in lines:
                tmp.write(line + "\n")
            if not tmp.tell():
                raise ValueError("The VoiceBank manifest has no samples")
            tmp.flush()
            os.replace(tmp.name, path)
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


def _bound_version(root, manifest, corpus):
    if corpus == root / CORPUS:
        with open_corpus(root, "voicebank_demand", retained=True) as (_, concrete):
            return PairVersion(manifest, concrete)
    return PairVersion(manifest, corpus)


class PairVersion(DatasetVersion):
    def __init__(self, manifest, corpus):
        self.corpus = corpus.resolve()
        self.rows = {}
        self._verified = {}
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                uid = row["id"]
                if uid in self.rows:
                    raise ValueError(f"Duplicate audio sample {uid}")
                self.rows[uid] = row
        names = {Path(source["asset"]).relative_to("corpora").parts[0]
                 for row in self.rows.values() for source in row.get("sources", {}).values()}
        self.source_roots = source_roots(corpus, names)

    def sample_ids(self, split):
        return [uid for uid, row in self.rows.items() if row["split"] == split]

    def _audio(self, row, field):
        path = self.corpus / row[field]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != row[field + "_sha256"]:
            raise ValueError(f"Audio checksum mismatch for {path}")
        values, rate = sf.read(BytesIO(content), dtype="float32", always_2d=True)
        if values.shape[1] != 1 or not len(values):
            raise ValueError(f"Expected nonempty mono audio in {path}")
        return resample(torch.from_numpy(values[:, 0]), rate, 16000)

    def verify_asset(self, path, digest):
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, digest)
        if self._verified.get(path) != identity:
            if _digest(path) != digest:
                raise ValueError(f"Audio checksum mismatch for {path}")
            self._verified[path] = identity

    def get_sample(self, sample_id):
        row = self.rows[sample_id]
        if "sources" in row:
            clean, noisy = render_pair(self.source_roots, row, self.verify_asset)
        else:
            clean, noisy = self._audio(row, "clean"), self._audio(row, "noisy")
        if clean.shape != noisy.shape:
            raise ValueError(f"Waveform lengths differ for {sample_id}")
        scale = noisy.abs().max() + 1e-9
        return Sample(sample_id, (clean / scale, noisy / scale), {"transcript": row["transcript"]})

    def iter_samples(self, *, split):
        for uid in self.sample_ids(split):
            yield self.get_sample(uid)


class VoiceBankPairs(CatalogDataset):
    catalog_reader = "methods.asr_guided_se.v1.catalog.audit_catalog"
    checks_legacy_environment = True

    @classmethod
    def dependencies(cls, name, components, plan):
        return ("soundfile", "duckdb", "torch", "torchaudio")

    @classmethod
    def resolve_settings(cls, settings, root):
        if set(settings) - {"manifest", "corpus", "sha256"}:
            raise ValueError("Unknown audio dataset settings")
        manifest = settings.get("manifest", MANIFEST)
        corpus = settings.get("corpus", CORPUS)
        expected = settings.get("sha256")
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

    @classmethod
    def build(cls, settings, *, root):
        return cls(root, **cls.resolve_settings(settings, root))

    def __init__(self, root, manifest, corpus, sha256):
        self.root = root
        self.manifest = manifest
        self.corpus = (root / corpus).absolute()
        super().__init__(store_path(root) / "datasets/asr_guided_se/catalog.sqlite3", sha256)
        # Direct Dataset API callers also retain the immutable manifest.
        retain_blob(store_path(root), sha256, root / manifest)
        self.register_fixed()

    def verify_generated(self, sample_id, regenerated):
        return matches_json(self.get_generated(sample_id), regenerated)

    def open_version(self, version_id):
        check_digest(version_id)
        path = _manifest(self.root, self.manifest, version_id)
        if _digest(path) != version_id:
            raise ValueError("Audio manifest version mismatch")
        return _bound_version(self.root, path, self.corpus)

    @classmethod
    def verify_version(cls, settings, root, version_id):
        from automl.dataset.catalog import connect
        from .catalog import registered_versions

        with connect(store_path(root) / "datasets/asr_guided_se/catalog.sqlite3", read_only=True) as db:
            if version_id not in registered_versions(db):
                raise ValueError(f"Unregistered VoiceBank version: {version_id}")
        checked = cls.resolve_settings({**settings, "sha256": version_id}, root)
        version = _bound_version(root, _manifest(root, checked["manifest"], version_id), root / checked["corpus"])
        for row in version.rows.values():
            if "sources" in row:
                for source in row["sources"].values():
                    version.verify_asset(source_path(version.source_roots, source), source["sha256"])
            else:
                for field in ("clean", "noisy"):
                    version.verify_asset(version.corpus / row[field], row[field + "_sha256"])


@dataclass
class WaveBatch:
    clean: torch.Tensor
    noisy: torch.Tensor
    references: list[torch.Tensor]
    spans: list[tuple[int, int, int, int]]

    @property
    def lengths(self):
        return torch.tensor([s[1] for s in self.spans], device=self.clean.device, dtype=torch.long)


def crop_batch(samples, window, seed, epoch, device):
    clean_rows, noisy_rows, references, spans = [], [], [], []
    for sample in samples:
        clean, noisy = sample.data
        full = len(clean)
        start = mix_seed("crop", seed, epoch, sample.sample_id) % (max(full - window, 0) + 1)
        content = min(full, window)
        pad = (0, window - content)
        clean_rows.append(torch.nn.functional.pad(clean[start:start + content], pad))
        noisy_rows.append(torch.nn.functional.pad(noisy[start:start + content], pad))
        references.append(clean)
        spans.append((start, content, window, full))
    return WaveBatch(torch.stack(clean_rows).to(device), torch.stack(noisy_rows).to(device), references, spans)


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
