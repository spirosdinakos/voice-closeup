"""Small audio helpers: reading, loudness, pauses, trimming."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import SAMPLE_RATE


def read(path: Path) -> np.ndarray:
    """A clip as numbers from -1 to 1. Refuses another sample rate: the voice would sound too fast or slow."""
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path} has {rate} Hz, expected {SAMPLE_RATE}")
    return wave.mean(axis=1)


def decode(path: Path) -> np.ndarray:
    """Any recording that FFmpeg can open, as one channel."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy()


def frame_rms(wave: np.ndarray, seconds: float) -> np.ndarray:
    """Cut the sound into short frames and give the average strength of each one."""
    hop = int(SAMPLE_RATE * seconds)
    count = len(wave) // hop
    return np.sqrt((wave[: count * hop].reshape(count, hop) ** 2).mean(axis=1) + 1e-12)


def loudness_db(wave: np.ndarray, seconds: float = 0.01) -> np.ndarray:
    """The same, in decibels: closer to how loud we hear it."""
    return 20 * np.log10(frame_rms(wave, seconds))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Every stretch of True values as (first, one past the last)."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(edges == 1)[0].tolist(), np.where(edges == -1)[0].tolist()))


def speech_end(wave: np.ndarray) -> float:
    """Seconds until the last sound."""
    rms = frame_rms(wave, 0.02)
    if len(rms) == 0:
        return 0.0
    loud = np.where(rms > max(0.01, rms.max() * 0.05))[0]
    return (loud[-1] + 1) * 0.02 if len(loud) else 0.0


def trim_end(wave: np.ndarray, keep: float = 0.25) -> np.ndarray:
    """Remove the silence after the last sound, but keep a short breath."""
    end = speech_end(wave)
    return wave[: int((end + keep) * SAMPLE_RATE)] if end else wave


def longest_pause(wave: np.ndarray) -> float:
    """The longest silence between the first and the last sound."""
    rms = frame_rms(wave, 0.02)
    if len(rms) == 0:
        return 0.0
    voiced = np.where(rms > rms.max() * 0.01)[0]
    quiet = runs(rms[voiced[0] : voiced[-1] + 1] <= rms.max() * 0.01)
    return max((b - a for a, b in quiet), default=0) * 0.02


def match_level(wave: np.ndarray, rms: float) -> np.ndarray:
    """Make a clip as loud as the voice sample, without letting it clip."""
    gain = min(rms / (np.sqrt((wave**2).mean()) + 1e-6), 0.99 / (np.abs(wave).max() + 1e-6))
    return np.clip(wave * gain, -1, 1)
