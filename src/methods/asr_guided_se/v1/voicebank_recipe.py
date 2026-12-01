"""Locate the original 48 kHz recordings and render a VoiceBank SNR-shift pair."""

import hashlib
from contextlib import contextmanager
from io import BytesIO
from pathlib import PurePosixPath

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import resample

from corpora.index import open_corpus

from .catalog import CORPUS_IDS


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
def open_source_path(corpus, source):
    name, *parts = PurePosixPath(source["asset"]).relative_to("corpora").parts
    corpus_id = CORPUS_IDS[name]
    if corpus.name == "corpora" and corpus.parent.name == "data":
        with open_corpus(corpus.parent.parent, corpus_id, retained=True) as (_, directory):
            yield directory.joinpath(*parts)
    else:
        registered = corpus / corpus_id
        directory = registered if registered.is_dir() else corpus / name
        yield directory.joinpath(*parts)


def read_source(corpus, source):
    reference = source["asset"]
    with open_source_path(corpus, source) as path, open_audio(path, source["sha256"], reference) as audio:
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
        return values[:, channel]


def render_pair(corpus, row):
    clean = read_source(corpus, row["sources"]["speech"]) * row["clean_scale"] * row["clean_gain"]
    noise = read_source(corpus, row["sources"]["noise"])
    noisy = clean + row["noise_gain"] * 10 ** (-row["snr_shift_db"] / 20) * noise

    def at_16k(audio):
        return resample(torch.from_numpy(audio.astype(np.float32)).view(1, -1), 48000, 16000).view(-1)

    return at_16k(clean), at_16k(noisy)
