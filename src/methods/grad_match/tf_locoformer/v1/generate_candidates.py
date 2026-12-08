"""Generate accepted 30 s DNS-Interspeech2020 recipes from the source corpus."""

import argparse
from collections import Counter, OrderedDict
from glob import glob
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import multiprocessing
from pathlib import Path
import platform
import random
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import soundfile as sf

from automl.experiment.state import json_bytes

from ._dns_audio import _CLIP_THRESHOLD, _EPS, _mix_signals, _resample, _rms, read_mono
from ._dns_recipes import _sources
from ._dns_snapshot import ALGORITHM, DNS_KAISER_RENDERER, DNS_SHARED_RETRY_POLICY, SAMPLE_RATE, _digest


_UPSTREAM = "70f19285c36cca4df2338f9248775ddc50980c6b"
_FRAMES = 30 * SAMPLE_RATE
_SILENCE = SAMPLE_RATE // 5
_CLIP_TRIES = 50
_ACTIVITY_WINDOW = SAMPLE_RATE // 20
_CLEAN_ACTIVITY = 0.6
_SNR = (-5, 15)
_TARGET_LEVEL = (-35, -15)
_RESAMPLE = "resampy_0.4.3_kaiser_best"
_ROLES = {"speech": "clean", "noise": "noise"}
_UTT_ID = re.compile(r".*reader_([0-9]*)_.*_([0-9]*)\.wav$", re.IGNORECASE)
_RESAMPLED_CACHE = 16


def _source_order(corpus, sources, shuffle_seed):
    # DNS-Challenge enumerates each flat directory, then shuffles clean and noise
    # with the same Python RNG in that order.
    rng = random.Random(shuffle_seed)
    pools = {}
    glob_order = {}
    for role, directory in _ROLES.items():
        paths = [Path(path).relative_to(corpus).as_posix()
                 for path in glob(str(corpus / "datasets" / directory / "*.wav"))]
        catalog = {source.relative_path: source for source in sources[role].values()}
        if not paths or set(paths) != catalog.keys():
            raise ValueError(f"DNS source catalog does not match datasets/{directory}/*.wav")
        glob_order[role] = paths.copy()
        rng.shuffle(paths)
        pools[role] = tuple(catalog[path] for path in paths)
    return pools, glob_order


def _is_clipped(wave):
    return bool((np.abs(wave) > _CLIP_THRESHOLD).any())


def _activity(wave):
    """DNS activitydetector on one complete 30-second signal."""
    normalized = wave * (10 ** (-25 / 20) / (_rms(wave) + _EPS))
    windows = normalized.reshape(-1, _ACTIVITY_WINDOW)
    # cumsum preserves the left-to-right additions of the reference's sum.
    energy = 20 * np.log10(np.cumsum(windows ** 2, axis=1)[:, -1] + _EPS)
    probability = 1 / (1 + np.exp(-(-1 + 0.2 * energy)))
    previous = np.concatenate(([0.0], probability[:-1]))
    alpha = np.where(probability > previous, 0.8, 0.05)
    smoothed = probability * alpha + previous * (1 - alpha)
    return float(np.count_nonzero(smoothed > 0.13) / len(smoothed))


def _utterance_id(speech, noise, snr, index):
    # The released generator truncates each role's name before ESPnet's greedy
    # reader/fileid extraction. Several short speech sources can share a mixture.
    names = ["-".join(piece["name"][:-4] for piece in pieces if "name" in piece)[:100]
             for pieces in (speech, noise)]
    filename = f"{names[0]}_{names[1]}_snr{snr}_fileid_{index}.wav"
    match = _UTT_ID.fullmatch(filename)
    if match is None:
        raise ValueError(f"No ESPnet utterance ID for DNS mixture {filename}")
    return f"reader_{match[1]}_fileid_{match[2]}"


class _Synthesis:
    def __init__(self, corpus, pools, cursors, rng, build_id, audio_cache=None):
        self.corpus = corpus
        self.pools = pools
        self.cursors = cursors
        self.rng = rng
        self.build_id = build_id
        self.audio_cache = audio_cache
        self.resampled = OrderedDict()

    def _next_source(self, role):
        sources, cursor = self.pools[role], self.cursors[role]
        with cursor.get_lock():
            # The reference starts its counter at zero and increments first.
            cursor.value += 1
            return sources[cursor.value % len(sources)]

    def _start(self, available, remaining):
        return int(self.rng.randint(0, available - remaining)) if available > remaining else 0

    def _payload(self, source):
        path = self.corpus / source.relative_path
        cached = None
        if self.audio_cache is not None:
            cached = self.audio_cache / source.sha256[:2] / source.sha256
            try:
                payload = cached.read_bytes()
            except FileNotFoundError:
                pass
            else:
                if sha256(payload).hexdigest() != source.sha256:
                    raise ValueError(f"DNS source SHA-256 mismatch for cache object {cached}")
                return payload
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != source.sha256:
            raise ValueError(f"DNS source SHA-256 mismatch for {path}")
        if cached is not None:
            # Workers can share the same cache, publishing only verified bytes.
            with NamedTemporaryFile(dir=cached.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(payload)
                    stream.close()
                    temporary.replace(cached)
                finally:
                    temporary.unlink(missing_ok=True)
        return payload

    def _segment(self, source, remaining):
        if source in self.resampled:
            self.resampled.move_to_end(source)
            wave, rate = self.resampled[source]
        else:
            with sf.SoundFile(BytesIO(self._payload(source))) as handle:
                rate = handle.samplerate
                if rate == SAMPLE_RATE:
                    start = self._start(handle.frames, remaining)
                    handle.seek(start)
                    return read_mono(handle, remaining), start, rate
                wave = _resample(read_mono(handle), rate)
            self.resampled[source] = (wave, rate)
            if len(self.resampled) > _RESAMPLED_CACHE:
                self.resampled.popitem(last=False)
        start = self._start(len(wave), remaining)
        return wave[start:start + remaining], start, rate

    def _build_signal(self, role, length, stats):
        wave = np.empty(length, dtype=np.float64)
        pieces = []
        pos = 0
        clipped = 0
        while pos < length:
            source = self._next_source(role)
            stats[f"{role}_sources_read"] += 1
            segment, start, rate = self._segment(source, length - pos)
            if _is_clipped(segment):
                stats[f"{role}_clip_skips"] += 1
                clipped += 1
                if clipped == _CLIP_TRIES:
                    return None
                continue
            if len(segment):
                pieces.append({"name": Path(source.relative_path).name, "source_rate": rate,
                               "start": start, "length": len(segment)})
                wave[pos:pos + len(segment)] = segment
                pos += len(segment)
            silence = min(length - pos, _SILENCE)
            if silence:
                pieces.append({"silence": silence})
                wave[pos:pos + silence] = 0
                pos += silence
        return wave, pieces

    def _signal(self, role, length, stats):
        while True:
            signal = self._build_signal(role, length, stats)
            if signal is None:
                stats[f"{role}_short_rejects"] += 1
                continue
            if role == "noise":  # The configured noise activity threshold is zero.
                return signal, None
            activity = _activity(signal[0])
            if activity > _CLEAN_ACTIVITY:
                return signal, activity
            stats["activity_rejects"] += 1

    def generate(self, index):
        stats = Counter()
        while True:
            (speech, speech_pieces), activity = self._signal("speech", _FRAMES, stats)
            # Retry short noise inside _signal so accepted speech survives.
            (noise, noise_pieces), _ = self._signal("noise", len(speech), stats)
            snr = int(self.rng.randint(*_SNR))
            level = int(self.rng.randint(*_TARGET_LEVEL))
            if any(_is_clipped(wave) for wave in _mix_signals(speech, noise, snr, level)):
                stats["post_clip_rejects"] += 1
                continue
            break

        return {
            "algorithm": ALGORITHM,
            "algorithm_version": 2,
            "realization_version": 1,
            "sample_rate": SAMPLE_RATE,
            "sources": {"speech": speech_pieces, "noise": noise_pieces},
            "draws": {
                "gen_index": index,
                "build_id": self.build_id,
                "snr_db": snr,
                "target_level_dbfs": level,
                "utt_id": _utterance_id(speech_pieces, noise_pieces, snr, index),
                "renderer": DNS_KAISER_RENDERER,
                "retry_policy": DNS_SHARED_RETRY_POLICY,
                "resample": _RESAMPLE,
                "clean_activity": activity,
                **stats,
            },
            "output": {"length": _FRAMES, "teacher": "dry_clean"},
        }, stats


_worker = None


def _init_worker(synthesis):
    global _worker
    _worker = synthesis


def _generate_row(index):
    recipe, stats = _worker.generate(index)
    recipe_bytes = json_bytes(recipe)
    case_id = sha256(recipe_bytes).hexdigest().encode("ascii")
    return b'{"case_id":"' + case_id + b'","doc_json":' + recipe_bytes + b"}\n", stats


def generate_candidates(corpus, output, source_catalog, *, count=360_000, workers=1,
                        numpy_seed=2, shuffle_seed=3, audio_cache=None):
    """Write a new, complete population and its source/acceptance provenance."""
    if type(count) is not int or count < 1 or type(workers) is not int or workers < 1:
        raise ValueError("count and workers must be positive integers")
    if type(numpy_seed) is not int or not 0 <= numpy_seed < 2 ** 32:
        raise ValueError("numpy_seed must be a nonnegative 32-bit integer")
    if type(shuffle_seed) is not int or shuffle_seed < 0:
        raise ValueError("shuffle_seed must be a nonnegative integer")
    corpus, output = Path(corpus).absolute(), Path(output)
    if output.exists():
        raise FileExistsError(f"DNS candidate destination already exists: {output}")
    catalog = Path(source_catalog).read_bytes()
    pools, glob_order = _source_order(corpus, _sources(json.loads(catalog), indexed=False), shuffle_seed)
    if audio_cache is not None:
        audio_cache = Path(audio_cache)
        audio_cache.mkdir(parents=True, exist_ok=True)
        for prefix in range(256):
            (audio_cache / f"{prefix:02x}").mkdir(exist_ok=True)
    # Compile the sequential Kaiser interpolation once before forking.
    _resample(np.zeros(480, dtype=np.float64), 48_000)
    # Use the official Pool.starmap chunk size and stream results to the new directory.
    chunk_size = (count + workers * 4 - 1) // (workers * 4)
    definition = {
        "dns_challenge_revision": _UPSTREAM,
        "implementation_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in ("generate_candidates.py", "_dns_audio.py")},
        "algorithm_version": 2,
        "retry_policy": DNS_SHARED_RETRY_POLICY,
        "renderer": DNS_KAISER_RENDERER,
        "sample_rate": SAMPLE_RATE,
        "frames": _FRAMES,
        "silence_frames": _SILENCE,
        "clean_activity_threshold": _CLEAN_ACTIVITY,
        "noise_activity_threshold": 0,
        "clipping_threshold": _CLIP_THRESHOLD,
        "max_clipped_pieces_per_signal_attempt": _CLIP_TRIES,
        "snr_db_half_open": list(_SNR),
        "target_level_dbfs_half_open": list(_TARGET_LEVEL),
        "resample": _RESAMPLE,
        "workers": workers,
        "process_start_method": "fork",
        "pool_chunk_size": chunk_size,
        "source_payload_cache": "sha256" if audio_cache is not None else None,
        "random": {"shuffle": "Python Random", "shuffle_seed": shuffle_seed,
                   "worker": "inherited NumPy RandomState", "numpy_seed": numpy_seed},
        "count": count,
        "source_counts": {role: len(pool) for role, pool in pools.items()},
        "glob_order_sha256": _digest(glob_order),
        "shuffled_order_sha256": _digest({role: [source.relative_path for source in pool]
                                         for role, pool in pools.items()}),
        "sources_sha256": sha256(catalog).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__,
                     "resampy": version("resampy"), "numba": version("numba")},
    }
    build_id = _digest(definition)
    context = multiprocessing.get_context("fork")
    cursors = {role: context.Value("q", 0) for role in pools}
    synthesis = _Synthesis(corpus, pools, cursors, np.random.RandomState(numpy_seed), build_id,
                           audio_cache=audio_cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    accepted_digest = sha256()
    statistics = Counter()
    with TemporaryDirectory(dir=output.parent, prefix=".dns-candidates-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        with (bundle / "accepted.jsonl").open("wb") as stream:
            with context.Pool(workers, initializer=_init_worker, initargs=(synthesis,)) as pool:
                rows = pool.imap(_generate_row, range(count), chunksize=chunk_size)
                for index, (row, stats) in enumerate(rows, 1):
                    stream.write(row)
                    accepted_digest.update(row)
                    statistics.update(stats)
                    if index % 5000 == 0 or index == count:
                        print(f"Accepted {index}/{count} DNS recipes in {perf_counter() - started:.1f} s", flush=True)
        for role, cursor in cursors.items():
            if cursor.value != statistics[f"{role}_sources_read"]:
                raise RuntimeError(f"Inconsistent DNS {role} source consumption")
        metadata = {
            "renderer": DNS_KAISER_RENDERER,
            "accepted_sha256": accepted_digest.hexdigest(),
            "sources_sha256": definition["sources_sha256"],
            "count": count,
            "build_id": build_id,
            "definition": definition,
            "statistics": dict(statistics),
            "elapsed_seconds": perf_counter() - started,
        }
        (bundle / "sources.json").write_bytes(catalog)
        (bundle / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"DNS candidate destination already exists: {output}")
        bundle.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="DNS2020 checkout with datasets/{clean,noise}")
    parser.add_argument("output", type=Path, help="new directory for accepted candidates")
    parser.add_argument("--source-catalog", type=Path, required=True, help="all corpus WAV paths and their SHA-256 values")
    parser.add_argument("--count", type=int, default=360_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--numpy-seed", type=int, default=2)
    parser.add_argument("--shuffle-seed", type=int, default=3)
    parser.add_argument("--audio-cache", type=Path, help="optional local cache for verified source WAV bytes")
    args = parser.parse_args()
    generate_candidates(args.corpus, args.output, args.source_catalog, count=args.count,
                        workers=args.workers, numpy_seed=args.numpy_seed, shuffle_seed=args.shuffle_seed,
                        audio_cache=args.audio_cache)


if __name__ == "__main__":
    main()
