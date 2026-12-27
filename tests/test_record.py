"""Recording a script: bad takes are found, repeated and replaced."""

import json

import numpy as np

from voice_closeup import config, record
from voice_closeup.record import Verdict, best_take

GOOD, HARD = "This sentence is easy to say.", "This one goes wrong the first time."


def speech(sentence: str) -> np.ndarray:
    return np.random.default_rng(0).standard_normal(int(len(sentence) / 14 * 24_000)).astype(np.float32) * 0.1


class FakeVoice:
    def generate(self, sentence, **_):
        import torch

        return torch.from_numpy(speech(sentence))[None]


class FakeListener:
    """Hears the first take of the hard sentence wrong."""

    def __init__(self):
        self.seen = 0

    def hear(self, waves):
        out = []
        for wave in waves:
            hard = len(wave) > 24_000 * 2.3
            self.seen += hard
            out.append(("something else entirely" if self.seen == 1 else HARD) if hard else GOOD)
        return out


def test_only_the_bad_take_is_recorded_again(work):
    script = work / "script.txt"
    script.write_text(f"{GOOD}\n\n{HARD}\n{GOOD}\n", encoding="utf-8")
    listener = FakeListener()
    record.main(script, load=FakeVoice, new_listener=lambda: listener)

    takes = {p.stem for p in (config.NARRATION / "takes").glob("*.flac")}
    assert takes == {f"{record.key(GOOD)}_1"} | {f"{record.key(HARD)}_{n}" for n in (1, 2, 3)}
    assert (config.NARRATION / f"{record.key(HARD)}.flac").exists()
    assert "0 of 2" in (config.NARRATION / "report.html").read_text(encoding="utf-8")


def test_best_take():
    assert best_take({1: Verdict(97, ["ending"]), 2: Verdict(95, []), 3: Verdict(96, [])}) == 3
    assert best_take({1: Verdict(96, []), 2: Verdict(96, [])}) == 1


def test_judge_names_the_problem():
    wave = speech(GOOD)
    assert record.judge(GOOD, GOOD, wave, {}).problems == []
    assert "words missing" in record.judge(GOOD, "This sentence", wave, {}).problems
    pause = np.concatenate([wave[:24_000], np.zeros(48_000, dtype=np.float32), wave[24_000:]])
    assert "long pause" in record.judge(GOOD, GOOD, pause, {}).problems


def test_study_closeup_script(work):
    file = work / "lesson.json"
    file.write_text(json.dumps({"scenes": [{"say": ["One.", "Two."]}, {"title": "x"}]}), encoding="utf-8")
    assert record.read_script(file) == ["One.", "Two."]
