"""TF-Locoformer DNS pairs and ESPnet-style chunk plans."""

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ._dns_audio import _mix_signals, _pcm16, _resample as _resample_kaiser, read_mono
from ._dns_recipes import DNSRecipes
from ._dns_snapshot import DNS_KAISER_RENDERER, DNSSnapshot, SAMPLE_RATE
from .transform import DNSChunkTransform, transform_batch


_PAIR_CACHE_SIZE = 64


@dataclass(frozen=True, slots=True)
class Chunk:
    sample_id: str
    start: int
    stop: int


def _mix(clean, noise, snr, level):
    noisy, clean, _ = _mix_signals(clean, noise, snr, level)
    if not np.isfinite(noisy).all() or not np.isfinite(clean).all():
        raise ValueError("DNS mixer produced non-finite samples")
    return _pcm16(noisy), _pcm16(clean)


def _resample(wave, rate):
    import soxr

    # The original recipe renderer uses librosa soxr_hq with fixed length.
    converted = soxr.resample(wave, rate, SAMPLE_RATE, quality="HQ")
    expected = math.ceil(len(wave) * (SAMPLE_RATE / rate))
    if len(converted) < expected:
        return np.pad(converted, (0, expected - len(converted)))
    return converted[:expected]


def _utterances_for_epoch(samples, epoch, seed, count):
    # ESPnet RawSampler reshuffles a rank-local utterance list once per cycle.
    cursor = count * (epoch - 1)
    selected = []
    while len(selected) < count:
        cycle, offset = divmod(cursor, len(samples))
        order = np.arange(len(samples))
        np.random.RandomState((cycle + seed) % 2 ** 32).shuffle(order)
        take = min(len(samples) - offset, count - len(selected))
        selected.extend(samples[index] for index in order[offset:offset + take])
        cursor += take
    return selected


def _chunk_batches(utterances, lengths, *, epoch, seed, width, shift, batch_size, cache_size, shuffle):
    rng = np.random.RandomState((epoch + seed) % 2 ** 32)
    cache = []
    batches = []

    def flush():
        if shuffle:
            rng.shuffle(cache)
        usable = len(cache) // batch_size * batch_size
        batches.extend(tuple(cache[start:start + batch_size])
                       for start in range(0, usable, batch_size))
        del cache[:usable]

    for sample_id in utterances:
        length = lengths[sample_id]
        if length <= width:
            continue
        # ESPnet draws from the candidate lengths even with a single configured length.
        chunk_length = int(rng.choice([width], size=1).item())
        count, tail = divmod(length - chunk_length, shift)
        offset = rng.randint(0, tail + 1) if shuffle else 0
        for index in range(count + 1):
            start = offset + index * shift
            cache.append(Chunk(sample_id, start, start + chunk_length))
        if len(cache) > cache_size:
            flush()
    flush()
    return tuple(batches)


def _redistribute(ranks, world_size, batch_size):
    chunks = [chunk for update in zip(*ranks, strict=True) for batch in update for chunk in batch]
    global_batch = world_size * batch_size
    return tuple(
        tuple(tuple(chunks[start:start + batch_size])
              for start in range(rank * batch_size, len(chunks), global_batch))
        for rank in range(world_size)
    )


class DNSData:
    """Picklable view of immutable cases, with bounded per-process rendering cache."""

    sample_rate = SAMPLE_RATE

    def __init__(
        self, snapshot: Path, corpus: Path, *, seed: int = 0, chunk_length: int = 64000,
        shift_ratio: float = 0.5, num_samples_per_epoch: int = 1000, num_cache_chunks: int = 1024,
        train_limit: int | None = None, valid_limit: int | None = None, recipe_world_size: int | None = None,
    ) -> None:
        if type(seed) is not int or not 0 <= seed < 2 ** 32:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        for name, value in {"chunk_length": chunk_length, "num_samples_per_epoch": num_samples_per_epoch,
                            "num_cache_chunks": num_cache_chunks, "train_limit": train_limit,
                            "valid_limit": valid_limit, "recipe_world_size": recipe_world_size}.items():
            if value is None and name in ("train_limit", "valid_limit", "recipe_world_size"):
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if chunk_length < 2:
            raise ValueError("chunk_length must be at least two samples")
        if (type(shift_ratio) not in (int, float) or not math.isfinite(shift_ratio)
                or shift_ratio * chunk_length < 1):
            raise ValueError("shift_ratio must produce a positive chunk shift")
        reader = DNSSnapshot if Path(snapshot).is_dir() else DNSRecipes
        self._snapshot = reader(snapshot, train_limit=train_limit, valid_limit=valid_limit)
        self.renderer = self._snapshot.renderer
        self._corpus = Path(corpus)
        self.snapshot_hash = self._snapshot.snapshot_hash
        self.corpus_digest = self._snapshot.corpus_digest
        self.dataset_name = self._snapshot.name
        self.recipe_format = self._snapshot.format
        self.chunk_length = chunk_length
        self._seed = seed
        self._shift = int(chunk_length * shift_ratio)
        self._num_samples_per_epoch = num_samples_per_epoch
        self._num_cache_chunks = num_cache_chunks
        self._recipe_world_size = recipe_world_size
        self._pairs = OrderedDict()

    def sample_ids(self, split: str) -> tuple[str, ...]:
        return self._snapshot.splits[split]

    def input_ids(self, sample_id: str) -> tuple[str, ...]:
        return self._snapshot.input_ids(sample_id)

    def close(self) -> None:
        self._pairs.clear()

    @property
    def recipe_world_size(self) -> int | None:
        return self._recipe_world_size

    def training_batches(self, epoch: int, world_size: int, batch_size: int):
        self._check_plan_args(epoch, world_size, batch_size)
        recipe_world = self._recipe_world_size or world_size
        global_batch = world_size * batch_size
        if global_batch % recipe_world:
            raise ValueError("DNS training global batch must be divisible by recipe_world_size")
        ranks = self._plan("train", epoch, recipe_world, global_batch // recipe_world)
        if recipe_world == world_size:
            return ranks
        return _redistribute(ranks, world_size, batch_size)

    def validation_batches(self, epoch: int, world_size: int, batch_size: int):
        return self.validation_plans(epoch, world_size, batch_size)[1]

    def validation_plans(self, epoch: int, world_size: int, batch_size: int):
        """Return the logical rank batches and their assignment to physical ranks."""
        self._check_plan_args(epoch, world_size, batch_size)
        if self._recipe_world_size is None:
            batches = self._plan("valid", epoch, world_size, batch_size)
            return batches, batches
        # The reference uses one validation chunk per logical rank and batch.
        ranks = self._plan("valid", epoch, self._recipe_world_size, 1)
        if self._recipe_world_size == world_size and batch_size == 1:
            return ranks, ranks
        return ranks, _redistribute(ranks, world_size, batch_size)

    @staticmethod
    def _check_plan_args(epoch, world_size, batch_size):
        if any(type(value) is not int or value < 1 for value in (epoch, world_size, batch_size)):
            raise ValueError("epoch, world_size and per-rank batch_size must be positive integers")

    def _plan(self, split, epoch, world_size, batch_size):
        samples = self.sample_ids(split)
        if len(samples) < world_size:
            raise ValueError(f"DNS {split} split has fewer than {world_size} utterances")
        shuffle = split == "train"
        cache_size = max(self._num_cache_chunks // world_size, batch_size)
        ranks = []
        for rank in range(world_size):
            utterances = samples[rank::world_size]
            if shuffle:
                utterances = _utterances_for_epoch(utterances, epoch, self._seed, self._num_samples_per_epoch)
            ranks.append(_chunk_batches(
                utterances, self._snapshot.lengths, epoch=epoch, seed=self._seed, width=self.chunk_length,
                shift=self._shift, batch_size=batch_size, cache_size=cache_size, shuffle=shuffle,
            ))
        updates = min(map(len, ranks))
        if updates == 0:
            raise ValueError(f"DNS {split} split has no complete chunk batches on at least one rank")
        return tuple(batches[:updates] for batches in ranks)

    def _read_span(self, span):
        path = self._corpus / span.source.relative_path
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != span.source.sha256:
            raise ValueError(f"DNS source SHA-256 mismatch for {path}")
        start, length = span.start, span.length
        kaiser = self.renderer == DNS_KAISER_RENDERER
        with sf.SoundFile(BytesIO(payload)) as handle:
            source_rate = handle.samplerate
            if span.expected_rate is not None and span.expected_rate != source_rate:
                raise ValueError(f"Unexpected sample rate for {path}: {source_rate}")
            frames = -1
            if source_rate == SAMPLE_RATE:
                if start + length > handle.frames:
                    raise ValueError(f"DNS source span {start}:{start + length} is outside {path}")
                handle.seek(start)
                frames = length
            if kaiser:
                wave = read_mono(handle, frames)
            else:
                wave = handle.read(frames, dtype="float64", always_2d=True).mean(axis=1)
        if source_rate != SAMPLE_RATE:
            resample = _resample_kaiser if kaiser else _resample
            wave = resample(wave, source_rate)[start:start + length]
        if len(wave) != length:
            raise ValueError(f"DNS source span {start}:{start + length} is outside {path}")
        return wave

    def _signal(self, pieces):
        return np.concatenate([np.zeros(p, dtype=np.float64) if isinstance(p, int) else self._read_span(p)
                               for p in pieces])

    def load_pair(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return read-only noisy and clean mono waveforms as float32 arrays."""
        if sample_id in self._pairs:
            self._pairs.move_to_end(sample_id)
            return self._pairs[sample_id]
        recipe = self._snapshot.mix(sample_id)
        pair = _mix(self._signal(recipe.speech), self._signal(recipe.noise), recipe.snr_db, recipe.target_level_dbfs)
        for wave in pair:
            wave.flags.writeable = False
        self._pairs[sample_id] = pair
        if len(self._pairs) > _PAIR_CACHE_SIZE:
            self._pairs.popitem(last=False)
        return pair

    def load_batch(self, batch: Sequence[Chunk]) -> tuple[torch.Tensor, torch.Tensor]:
        """Render with the default chunk transform and return CPU tensors."""
        noisy, clean, _ = transform_batch(self, batch, DNSChunkTransform({}))
        return noisy, clean
