import multiprocessing
from hashlib import sha256

import numpy as np
import pytest

from methods.grad_match.tf_locoformer.v1 import generate_candidates as generation
from methods.grad_match.tf_locoformer.v1._dns_snapshot import Source


def _take_sources(generator, output):
    sources = [generator._next_source("noise").relative_path for _ in range(2)]
    output.send((sources, generator.rng.randint(0, 100000, size=2).tolist()))
    output.close()


def test_workers_share_a_wrapping_cursor_and_inherit_the_parent_rng(tmp_path):
    context = multiprocessing.get_context("fork")
    noise = tuple(Source(f"noise_{i}.wav", "") for i in range(3))
    cursor = context.Value("q", 0)
    generator = generation._Synthesis(tmp_path, {"noise": noise}, {"noise": cursor},
                                      np.random.RandomState(2), "test")
    results = []
    for _ in range(2):
        incoming, outgoing = context.Pipe(duplex=False)
        with incoming, outgoing:
            worker = context.Process(target=_take_sources, args=(generator, outgoing))
            worker.start()
            outgoing.close()
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join()
            assert worker.exitcode == 0
            results.append(incoming.recv())
    assert results[0][0] == ["noise_1.wav", "noise_2.wav"]
    assert results[1][0] == ["noise_0.wav", "noise_1.wav"]
    assert cursor.value == 4
    assert results[0][1] == results[1][1] == np.random.RandomState(2).randint(0, 100000, size=2).tolist()


def test_signal_retry_consumes_rejects_and_preserves_clean_until_mix_rejection(tmp_path, monkeypatch):
    context = multiprocessing.get_context("fork")
    pools = {
        "speech": tuple(Source(f"reader_{i:05d}_0.wav", "") for i in range(4)),
        "noise": (Source("noise.wav", ""),),
    }
    cursors = {role: context.Value("q", 0) for role in pools}
    generator = generation._Synthesis(tmp_path, pools, cursors, np.random.RandomState(2), "test")
    events = []

    def segment(source, remaining):
        if source.relative_path.startswith("reader"):
            position = cursors["speech"].value
            events.append(("speech", position))
            wave = np.zeros(remaining) if position == 1 else np.full(remaining, 0.2)
        else:
            position = cursors["noise"].value
            events.append(("noise", position))
            if position == 1:
                wave = np.full(100, 0.2)
            elif 2 <= position <= 51:
                wave = np.ones(remaining)
            else:
                wave = np.full(remaining, 0.2)
        return wave, 0, 16000

    def mix(clean, noise, _snr, _level):
        clipped = len([event for event in events if event[0] == "mix"]) == 0
        events.append(("mix", clipped))
        return np.full_like(clean, float(clipped)), clean, noise

    monkeypatch.setattr(generator, "_segment", segment)
    monkeypatch.setattr(generation, "_mix_signals", mix)
    recipe, stats = generator.generate(0)
    assert events == ([("speech", 1), ("speech", 2)]
                      + [("noise", i) for i in range(1, 53)]
                      + [("mix", True), ("speech", 3), ("noise", 53), ("mix", False)])
    assert stats == {
        "speech_sources_read": 3, "activity_rejects": 1, "noise_sources_read": 53,
        "noise_clip_skips": 50, "noise_short_rejects": 1, "post_clip_rejects": 1,
    }
    assert recipe["sources"]["speech"] == [
        {"name": "reader_00003_0.wav", "start": 0, "length": 480000, "source_rate": 16000},
    ]


def test_local_cache_identifies_the_source_by_content(tmp_path):
    payload = b"DNS source WAV bytes"
    source = Source("noise.wav", sha256(payload).hexdigest())
    path = tmp_path / source.relative_path
    path.write_bytes(payload)
    cache = tmp_path / "cache"
    shard = cache / source.sha256[:2]
    shard.mkdir(parents=True)
    generator = generation._Synthesis(tmp_path, {}, {}, None, "test", audio_cache=cache)
    assert generator._payload(source) == payload
    path.unlink()
    assert generator._payload(source) == payload
    (shard / source.sha256).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="DNS source SHA-256 mismatch for cache object"):
        generator._payload(source)
