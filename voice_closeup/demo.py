"""The whole project in one sitting: read for five minutes, then hear yourself say something you never read.

Both trainings run with settings for very little speech. The voice learns in small steps and few rounds: with 10 rounds
and a learning rate of 1e-4 it learned the sentences by heart, and the check loss rose from 4.29 to 5.33. The sound
can take more rounds. It is a demo: a voice for real work needs an hour of speech or more.
"""

import os
import subprocess
import sys
import time

from . import config
from .permission import need_permission

SETTINGS = """language = "{language}"
[voice]
epochs = 3
accumulate = 4
learning_rate = 2e-5
warmup_steps = 3
save_every = 3
[sound]
epochs = 10
accumulate = 4
learning_rate = 1e-4
warmup_steps = 10
save_every = 20
"""
STEPS = [
    ("Read the sentences", ["read-aloud"]),
    ("Whisper checks every clip", ["check"]),
    ("Make the voice sample", ["sample", "--minutes", "5"]),
    ("Voice training: how you speak", ["train-voice", "--continue"]),
    ("Sound training: how your voice sounds", ["train-sound", "--continue"]),
    ("Every version says the same sentences", ["compare"]),
]


def main(language: str) -> None:
    """Run every step in a program of its own, so the memory of the graphics card is empty each time."""
    config.WORK.mkdir(parents=True, exist_ok=True)
    settings = config.WORK / "settings.toml"
    if not settings.exists():
        settings.write_text(SETTINGS.format(language=language), encoding="utf-8")
    need_permission()
    started = time.time()
    for number, (name, command) in enumerate(STEPS, 1):
        print(f"\n=== {number} of {len(STEPS)}: {name}", flush=True)
        environment = os.environ | {"VOICE_WORK": str(config.WORK)}
        if subprocess.run([sys.executable, "-m", "voice_closeup", *command], env=environment).returncode:
            raise SystemExit("\nStopped here. Start the demo again to go on from this step.")
        if number == 1:
            started = time.time()  # reading takes as long as it takes
    print(f"\nDEMO FINISHED. Checking, both trainings and comparing took {(time.time() - started) / 60:.0f} minutes.")
