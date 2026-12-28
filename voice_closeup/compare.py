"""Step 6. The same sentences from every version, next to each other. Your ear decides, not the loss."""

import html
import shutil
from pathlib import Path

import soundfile as sf

from . import config, text, trainer
from . import model as chatterbox
from .permission import need_permission
from .trainer import best_save, chosen_save, list_saves

SENTENCES = {
    "el": [
        "Καλησπέρα. Σήμερα θα δούμε τους πίνακες. Προσέξτε πώς φτάνουμε στη λύση.",
        "Τι βλέπουμε εδώ; Πάλι μια συλλογή στοιχείων. Και πόσα είναι;",
        "Αν το αφήσουμε έτσι, το πρόγραμμα θα σταματήσει. Γι' αυτό ελέγχουμε πρώτα, και μετά προχωράμε.",
    ],
    "en": [
        "Good evening. Today we look at arrays. Watch how we get to the solution.",
        "What do we see here? Another collection of items. And how many are there?",
        "If we leave it like this, the program will stop. So we check first, and then we go on.",
    ],
}
STYLE = """body{font:16px/1.5 system-ui,sans-serif;max-width:820px;margin:32px auto;padding:0 16px;color:#1c2b33}
section{border:1px solid #d5dfe3;border-radius:10px;padding:4px 18px 14px;margin:16px 0}audio{width:100%}"""


def versions() -> list[tuple[str, Path | None, Path | None]]:
    """(name, voice save, sound save), from no training to both trainings."""
    found: list[tuple[str, Path | None, Path | None]] = [("Voice sample only, no training", None, None)]
    voices = list_saves(config.VOICE_SAVES)
    if not voices:
        return found
    best, last = best_save(config.VOICE_SAVES) or voices[-1], voices[-1]
    for save, note in dict([(best, "lowest check loss"), (last, "last save")]).items():
        found.append((f"Trained voice, step {trainer.step_of(save)} ({note})", save, None))
    sound = best_save(config.SOUND_SAVES)
    if sound:
        voice = chosen_save(config.VOICE_SAVES)
        name = f"Trained voice (step {trainer.step_of(voice)}) and trained sound (step {trainer.step_of(sound)})"
        found.append((name, voice, sound))
    return found


def sentences(language: str) -> list[str]:
    """The sentences to compare: your own from test_sentences.txt, or a few ready ones."""
    own = config.WORK / "test_sentences.txt"
    if own.exists():
        return [line.strip() for line in own.read_text(encoding="utf-8").splitlines() if line.strip()]
    return SENTENCES.get(language, SENTENCES["en"])


def main() -> None:
    """Let every version say the same sentences with the same seed, and put the recordings on one page."""
    need_permission()
    settings = config.load_settings()
    config.COMPARE.mkdir(parents=True, exist_ok=True)
    texts, tracks = sentences(settings.language), {}
    names = []
    for v, (name, voice, sound) in enumerate(versions()):
        names.append(name)
        model = chatterbox.load(voice, sound)
        for i, sentence in enumerate(texts):
            wave = chatterbox.speak(model, text.prepare(sentence, settings.language), settings.seed, settings)
            tracks[i, v] = f"{i}_{v}.wav"
            sf.write(config.COMPARE / tracks[i, v], wave, config.SAMPLE_RATE)
        # One model at a time: two do not fit on a small card.
        del model
        print(f"{name}: done", flush=True)

    page = [f'<!doctype html><meta charset="utf-8"><title>Compare</title><style>{STYLE}</style><h1>Compare</h1>']
    for i, sentence in enumerate(texts):
        players = ""
        if (config.REAL / f"{i}.wav").exists():
            shutil.copy(config.REAL / f"{i}.wav", config.COMPARE / f"{i}_real.wav")
            players = f'<p>The real person<br><audio controls preload="none" src="{i}_real.wav"></audio></p>'
        players += "".join(
            f'<p>{html.escape(name)}<br><audio controls preload="none" src="{tracks[i, v]}"></audio></p>'
            for v, name in enumerate(names)
        )
        page.append(f"<section><h2>{html.escape(sentence)}</h2>{players}</section>")
    (config.COMPARE / "compare.html").write_text("\n".join(page), encoding="utf-8")
    print(f"Open {config.COMPARE / 'compare.html'}")
