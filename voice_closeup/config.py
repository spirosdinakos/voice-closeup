"""Folders and settings. Everything private lives in the work folder, which git ignores."""

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

WORK = Path(os.environ.get("VOICE_WORK", "work")).resolve()

RECORDINGS = WORK / "recordings"
CLIPS = WORK / "clips"
CLIP_LIST = WORK / "clips.json"
CHECKED = WORK / "checked.jsonl"
TRAIN_LIST = WORK / "train_list.json"
SPLIT = WORK / "split.json"
TOKENS = WORK / "tokens.pt"
SAMPLE = WORK / "voice_sample.wav"
VOICE_SAVES = WORK / "voice_saves"
SOUND_SAVES = WORK / "sound_saves"
COMPARE = WORK / "compare"
REAL = WORK / "real"  # real recordings of the test sentences, if there are any
NARRATION = WORK / "narration"
PERMISSION = WORK / "permission.txt"

SAMPLE_RATE = 24_000  # what Chatterbox speaks


@dataclass(frozen=True)
class TrainSettings:
    """One training run. The defaults of both runs are in Settings below."""

    rank: int
    alpha: int
    learning_rate: float
    warmup_steps: int
    epochs: int = 3
    accumulate: int = 8
    save_every: int = 50
    weight_decay: float = 0.01
    max_hours: float = 0  # 0 = no limit


@dataclass(frozen=True)
class Settings:
    """Everything that can be changed in settings.toml. The defaults are the values that worked for us."""

    language: str = "el"
    seed: int = 1000
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    temperature: float = 0.8
    whisper_model: str = "openai/whisper-large-v3"
    voice: TrainSettings = field(
        default_factory=lambda: TrainSettings(rank=32, alpha=64, learning_rate=4e-5, warmup_steps=50)
    )
    sound: TrainSettings = field(
        default_factory=lambda: TrainSettings(
            rank=16,
            alpha=16,
            learning_rate=1e-4,
            warmup_steps=100,
            accumulate=4,
            save_every=200,
            weight_decay=0.0,
            max_hours=6,
        )
    )


def load_settings(path: Path | None = None) -> Settings:
    """Defaults, changed by settings.toml (in the work folder) if it exists."""
    path = path or WORK / "settings.toml"
    if not path.exists():
        return Settings()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    base = Settings()
    for name in ("voice", "sound"):
        if name in data:
            old = getattr(base, name)
            data[name] = TrainSettings(**{f.name: getattr(old, f.name) for f in fields(old)} | data[name])
    return Settings(**data)
