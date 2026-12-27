"""Cutting recordings into whole sentences, and keeping only the clips that are right."""

import json

import numpy as np
import pytest
import soundfile as sf

from voice_closeup import audio, check, config, cut, sample, subtitles, text
from voice_closeup.permission import need_permission

RATE = config.SAMPLE_RATE


def recording(*parts: tuple[float, float]) -> np.ndarray:
    """(seconds, loudness) one after the other, as noise that sounds like speech to the loudness meter."""
    rng = np.random.default_rng(0)
    waves = [
        rng.standard_normal(int(s * RATE)) * level + rng.standard_normal(int(s * RATE)) * 0.0002 for s, level in parts
    ]
    return np.concatenate(waves).astype(np.float32)


def test_groups_hold_whole_sentences():
    cues = [
        (0, 2, "First half"),
        (2, 4, "of it."),
        (5, 7, "Second one."),
        (8, 10, "No end here"),
        (12, 15, "A new one."),
    ]
    texts = [s.text for s in cut.group_sentences(cues)]
    assert texts == ["First half of it."] + ["Second one."]


def test_nothing_after_a_broken_sentence_starts_in_the_middle():
    cues = [(0, 3, "It never ends"), (6, 9, "and goes on."), (10, 13, "Clean.")]
    assert [s.text for s in cut.group_sentences(cues)] == ["Clean."]


def test_cut_finds_the_real_pause_when_subtitles_are_wrong():
    wave = recording((1, 0), (4, 0.2), (1, 0))
    level = audio.loudness_db(wave)
    span = cut.Span(start=1.2, end=4.8, text="x" * 50, before=0, after=6)  # both times 0.2 s off
    clip, reason = cut.cut_span(wave, level, span)
    assert reason == ""
    assert len(clip) / RATE == pytest.approx(4 + 0.08 + 0.2, abs=0.05)


def test_cut_refuses_a_sentence_without_a_pause():
    wave = recording((6, 0.2), (1, 0))
    clip, reason = cut.cut_span(wave, audio.loudness_db(wave), cut.Span(3, 6, "x" * 40, 3, 7))
    assert clip is None and reason == "no pause before it"


def test_long_pauses_inside_a_clip_are_shortened():
    wave = recording((1, 0), (2, 0.2), (3, 0), (2, 0.2), (1, 0))
    clip, _ = cut.cut_span(wave, audio.loudness_db(wave), cut.Span(1, 8, "x" * 60, 0, 9))
    assert len(clip) / RATE == pytest.approx(4 + 0.45 + 0.28, abs=0.06)


def test_whole_first_part(work):
    """Recording and subtitles in, a list of good clips and a voice sample out."""
    config.RECORDINGS.mkdir()
    sf.write(config.RECORDINGS / "talk.wav", recording((1, 0), (6, 0.2), (1, 0), (6, 0.2), (1, 0)), RATE)
    said = [
        "This is the first sentence of the test, and it is long enough to be kept.",
        "This is the second sentence, and nobody will ever hear it said like this.",
    ]
    cues = [(1.0, 7.0, said[0]), (8.0, 14.0, said[1])]
    subtitles.save_vtt(cues, config.RECORDINGS / "talk.vtt")
    cut.main()
    assert len(json.loads(config.CLIP_LIST.read_text(encoding="utf-8"))) == 2

    class Listener:
        def hear(self, waves):
            return [said[0], "Something else is said here."][: len(waves)]

    check.main(Listener())
    kept = json.loads(config.TRAIN_LIST.read_text(encoding="utf-8"))
    assert [c["text"] for c in kept] == [said[0]]
    sample.main(minutes=0.05)
    assert sf.info(config.SAMPLE).duration > 6


def test_check_needs_the_first_and_the_last_words():
    whole = "we open the file and then we close it again"
    assert check.is_good(check.judge(whole, whole.upper()))
    assert not check.is_good(check.judge(whole, "we open the file and then"))


def test_greek_spelling_does_not_count():
    assert text.sounds("τη θέση") == text.sounds("τι θέσει")
    assert text.sounds("while", {"while": "γουάιλ"}) == text.sounds("γουάιλ")
    assert text.prepare("Τι είναι; Το for.", "el", {"for": "φορ"}) == "Τι είναι? Το φορ."


def test_no_permission_no_work(work, monkeypatch):
    config.PERMISSION.unlink()
    answers = iter(["Someone", "no"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    with pytest.raises(SystemExit):
        need_permission()
    assert not config.PERMISSION.exists()
