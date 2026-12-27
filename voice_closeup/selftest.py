"""Does everything work on this computer? About 15 minutes, with the voice that Chatterbox brings along.

It makes a few clips with that voice and sends them through every step: check, sample, both trainings (stopped and
continued), compare and record. It proves that the steps work and that the memory is enough. It teaches nothing useful.
"""

import json
import shutil

import soundfile as sf

from . import check, compare, config, model, record, sample, train_sound, train_voice

SENTENCES = [
    "Good evening, everybody. Today we will look at the first program, and we will read it line by line.",
    "A variable is a name for a place in the memory, and we can put a new value there at any time.",
    "What happens if the file is not there? The program stops, unless we have thought about it before.",
    "Take a piece of paper, write down the numbers, and do it by hand before you write any code.",
    "The loop starts at zero, it runs while the condition is true, and it adds one in every round.",
    "We test the program with an empty list, with one element, and then with a very long one.",
]
SETTINGS = """language = "en"
[voice]
epochs = 1
accumulate = 4
save_every = 2
warmup_steps = 2
[sound]
epochs = 1
accumulate = 4
save_every = 2
warmup_steps = 2
"""


def make_clips(copies: int = 4) -> None:
    """Let Chatterbox's own voice say a few sentences, in a few different ways."""
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    voice = ChatterboxMultilingualTTS.from_pretrained(device=model.device())
    settings, clips = config.load_settings(), []
    for copy in range(copies):
        for i, sentence in enumerate(SENTENCES):
            wave = model.speak(voice, sentence, 1000 + copy, settings)
            clips.append({"id": f"T{copy}_{i}", "text": sentence, "seconds": round(len(wave) / config.SAMPLE_RATE, 2)})
            sf.write(config.CLIPS / f"{clips[-1]['id']}.wav", wave, config.SAMPLE_RATE)
    config.CLIP_LIST.write_text(json.dumps(clips), encoding="utf-8")


def main() -> None:
    """Run every step, one after the other, in a folder of its own."""
    if config.WORK.exists():
        shutil.rmtree(config.WORK)
    config.CLIPS.mkdir(parents=True)
    config.PERMISSION.write_text("Speaker: the built-in voice of Chatterbox\n", encoding="utf-8")
    (config.WORK / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    script = config.WORK / "script.txt"
    script.write_text("\n".join(SENTENCES[:3]), encoding="utf-8")

    steps = [
        ("clips", make_clips),
        ("check", check.main),
        ("sample", lambda: sample.main(minutes=1)),
        ("voice training", lambda: train_voice.main(stop_after=2)),
        ("voice training, continued", lambda: train_voice.main(resume=True)),
        ("sound training", lambda: train_sound.main(stop_after=2)),
        ("sound training, continued", lambda: train_sound.main(resume=True)),
        ("compare", compare.main),
        ("record", lambda: record.main(script)),
    ]
    for number, (name, step) in enumerate(steps, 1):
        print(f"\n=== {number} of {len(steps)}: {name}", flush=True)
        step()
    print("\nSELF TEST PASSED. Every step works on this computer.")
