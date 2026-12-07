"""Locate the original 48 kHz recordings and render a VoiceBank SNR-shift pair."""

import hashlib
import math
from contextlib import contextmanager
from io import BytesIO
from pathlib import PurePosixPath

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import resample

from corpora.index import open_corpus

from .catalog import CORPUS_IDS
from .waveform import require_mono


@contextmanager
def open_audio(path, digest, reference):
    """Verify an immutable byte snapshot and decode that snapshot."""
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing audio {reference}") from None
    except OSError as exc:
        raise OSError(f"Cannot read audio {reference}: {exc.strerror or type(exc).__name__}") from None
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Audio checksum mismatch for {reference}")
    try:
        with sf.SoundFile(BytesIO(content)) as audio:
            yield audio
    except sf.LibsndfileError as exc:
        raise ValueError(f"Unreadable audio in {reference}: {exc.error_string}") from None


@contextmanager
def open_source_path(corpus, source, *, corpus_path=None):
    name, *parts = PurePosixPath(source["asset"]).relative_to("corpora").parts
    corpus_id = CORPUS_IDS[name]
    if corpus_path is not None:
        yield corpus_path(corpus_id).joinpath(*parts)
    elif corpus.name == "corpora" and corpus.parent.name == "data":
        with open_corpus(corpus.parent.parent, corpus_id, retained=True) as (_, directory):
            yield directory.joinpath(*parts)
    else:
        registered = corpus / corpus_id
        directory = registered if registered.is_dir() else corpus / name
        yield directory.joinpath(*parts)


def read_source(corpus, source, *, corpus_path=None):
    reference = source["asset"]
    with (
        open_source_path(corpus, source, corpus_path=corpus_path) as path,
        open_audio(path, source["sha256"], reference) as audio,
    ):
        start, end, channel = source["start"], source["end"], source["channel"]
        if audio.samplerate != 48000:
            raise ValueError(f"Expected 48000 Hz in {reference}, found {audio.samplerate} Hz")
        if not 0 <= start < end <= audio.frames:
            raise ValueError(f"Invalid source span [{start}, {end}) in {reference} with {audio.frames} frames")
        if not 0 <= channel < audio.channels:
            raise ValueError(f"Invalid source channel {channel} in {reference} with {audio.channels} channels")
        audio.seek(start)
        values = audio.read(end - start, always_2d=True, dtype="float64")
        if len(values) != end - start:
            raise ValueError(f"Incomplete 48 kHz source span in {reference}")
        track = values[:, channel]
        if not np.isfinite(track).all():
            raise FloatingPointError(f"Non-finite values in decoded audio {reference}, channel {channel}")
        return track


def render_pair(corpus, row, *, corpus_path=None):
    speech = read_source(corpus, row["sources"]["speech"], corpus_path=corpus_path)
    noise = read_source(corpus, row["sources"]["noise"], corpus_path=corpus_path)
    try:
        with np.errstate(over="raise", invalid="raise"):
            clean = speech * row["clean_scale"] * row["clean_gain"]
            noise_scale = row["noise_gain"] * 10 ** (-row["snr_shift_db"] / 20)
            if not math.isfinite(noise_scale):
                raise FloatingPointError("Non-finite noise scale")
            noisy = clean + noise_scale * noise
            clean, noisy = (torch.from_numpy(track.astype(np.float32)) for track in (clean, noisy))
    except (FloatingPointError, OverflowError) as exc:
        raise FloatingPointError(f"Non-finite values while mixing or converting VoiceBank utterance {row['id']}") from exc

    clean, noisy = (resample(track, 48000, 16000) for track in (clean, noisy))
    require_mono(clean, f"resampled clean waveform for {row['id']}")
    require_mono(noisy, f"resampled noisy waveform for {row['id']}")
    return clean, noisy
