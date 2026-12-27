"""Step 3. Join the cleanest clips into one long sample. It tells the model who is speaking."""

import json

import numpy as np
import soundfile as sf

from . import audio, config
from .permission import need_permission


def cleanness(wave: np.ndarray) -> float:
    """Higher is better: mostly speech, no clipping, steady loudness."""
    level = 20 * np.log10(audio.frame_rms(wave, 0.02))
    level -= level.max()
    speech = level[level > -35]
    return float((level > -35).mean() - 5 * (np.abs(wave) > 0.98).mean() - 0.05 * np.std(speech))


def main(minutes: float = 30) -> None:
    """Take the cleanest clips first until the sample is long enough."""
    need_permission()
    clips = json.loads(config.TRAIN_LIST.read_text(encoding="utf-8"))
    waves = [audio.read(config.CLIPS / f"{c['id']}.wav") for c in clips if c["seconds"] >= 5]
    if not waves:
        raise SystemExit("No clips of 5 seconds or more.")
    waves.sort(key=cleanness, reverse=True)
    pause = np.zeros(int(0.3 * config.SAMPLE_RATE), dtype=np.float32)
    parts, total = [], 0
    for wave in waves:
        parts += [wave, pause]
        total += len(wave) + len(pause)
        if total >= minutes * 60 * config.SAMPLE_RATE:
            break
    sf.write(config.SAMPLE, np.concatenate(parts), config.SAMPLE_RATE)
    print(f"{config.SAMPLE.name}: {total / config.SAMPLE_RATE / 60:.1f} minutes. Next: train-voice")
