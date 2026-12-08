"""Shared waveform arithmetic for DNS recipe generation and replay."""

from io import BytesIO
import math

import numpy as np
import soundfile as sf

from ._dns_snapshot import SAMPLE_RATE


_EPS = np.finfo(np.float64).eps
_CLIP_THRESHOLD = 0.99


def read_mono(handle, frames=-1):
    wave = handle.read(frames, dtype="float64")
    if wave.ndim == 2:
        wave = wave.T.sum(axis=0) / wave.shape[1]
    return wave


def _resample(wave, rate):
    # The kaiser_best path of librosa 0.9.2 with fix=True and scale=False.
    from resampy import resample

    if not np.isfinite(wave).all():
        raise ValueError("DNS source contains non-finite samples")
    converted = resample(wave, rate, SAMPLE_RATE, filter="kaiser_best", axis=-1, parallel=False)
    expected = math.ceil(len(wave) * (SAMPLE_RATE / rate))
    if len(converted) < expected:
        return np.pad(converted, (0, expected - len(converted)), mode="constant")
    return converted[:expected]


def _rms(wave):
    return (wave ** 2).mean() ** 0.5


def _normalize(wave):
    wave = wave / (float(np.max(np.abs(wave))) + _EPS)
    return wave * (10 ** (-25 / 20) / (_rms(wave) + _EPS))


def _mix_signals(clean, noise, snr, level):
    """Apply the DNS snr_mixer to equal-length signals with fixed draw values."""
    clean = _normalize(clean)
    noise = _normalize(noise)
    noise *= _rms(clean) / (10 ** (snr / 20)) / (_rms(noise) + _EPS)
    noisy = clean + noise
    gain = 10 ** (level / 20) / (_rms(noisy) + _EPS)
    noisy *= gain
    clean *= gain
    noise *= gain
    peak = float(np.max(np.abs(noisy)))
    if peak > _CLIP_THRESHOLD:
        divisor = peak / (_CLIP_THRESHOLD - _EPS)
        noisy /= divisor
        clean /= divisor
        noise /= divisor
    return noisy, clean, noise


def _pcm16(wave):
    # Use libsndfile's float-to-PCM conversion, as in the DNS WAV writer.
    handle = BytesIO()
    sf.write(handle, wave, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    handle.seek(0)
    return sf.read(handle, dtype="float32")[0]
