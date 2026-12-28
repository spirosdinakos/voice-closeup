"""Writing a text and hearing it: long texts are cut, and every take is saved."""

import numpy as np

from voice_closeup import config, say, text


def test_parts_keep_every_word_and_stay_short():
    written = "Πρώτη πρόταση. Τι λες; Ναι!\nΝέα γραμμή χωρίς τελεία\n\n" + "λέξη " * 100 + "τέλος."
    found = say.parts(written)
    assert " ".join(found).split() == written.split()
    assert max(map(len, found)) <= say.LONGEST
    assert found[0] == "Πρώτη πρόταση. Τι λες; Ναι!" and found[1].startswith("Νέα γραμμή")


def test_nothing_to_say():
    assert say.parts(" \n ... \n") == []


def test_model_loads_once_and_the_same_text_gives_a_new_take(work, monkeypatch):
    loaded, seeds = [], []
    monkeypatch.setattr(say.chatterbox, "load", lambda voice, sound: loaded.append(voice) or "model")

    def speak(model, written, seed, settings):
        seeds.append(seed)
        return np.full(config.SAMPLE_RATE, 0.1, dtype=np.float32)

    monkeypatch.setattr(say.chatterbox, "speak", speak)
    speaker = say.Speaker()
    for name in ("a", "a", "b"):
        speaker.say("Hello.", (name, None, None), report=lambda message: None)
    assert len(loaded) == 2 and len(set(seeds)) == 3
    assert [f.name for f in sorted(speaker.folder.glob("*.wav"))] == ["001.wav", "002.wav", "003.wav"]
    assert len((speaker.folder / "said.txt").read_text(encoding="utf-8").splitlines()) == 3


def test_spaces_before_signs_are_removed():
    assert text.prepare("Καλημέρα , τι κάνετε ; Όλα  καλά ;", "el") == "Καλημέρα, τι κάνετε? Όλα καλά?"
