"""Reading aloud: the texts, one finished take, and the lists for the next steps."""

import json

import numpy as np
import pytest
import soundfile as sf

from voice_closeup import config, read_aloud

RATE = read_aloud.MICROPHONE_RATE
TEXT = "A sentence of about sixty letters, read in about four seconds."


def take(speech=4.0, before=0.5, after=0.5, strength=0.3, click=False):
    """A tone that sounds like syllables, with quiet noise around it, like a microphone gives it."""
    rng = np.random.default_rng(1)
    t = np.arange(int(speech * RATE)) / RATE
    tone = strength * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    wave = np.concatenate([np.zeros(int(before * RATE)), tone, np.zeros(int(after * RATE))])
    if click:
        wave[-1200:-240] = 0.5
    return (wave + rng.normal(0, 0.0005, len(wave))).astype(np.float32)


@pytest.mark.parametrize("language", ["el", "en"])
def test_texts_fit_five_minutes(work, language):
    lines = read_aloud.load_lines(language)
    train = [line for line in lines if not line.test]
    assert len(train) == 42 and len(lines) - len(train) == 3
    assert len({line.id for line in train}) == len(train)
    assert 3.5 < sum(len(line.text) for line in lines) / 15 / 60 < 5.5


def test_take_is_trimmed_and_gets_the_same_level():
    clip, problem = read_aloud.clean_take(take(before=1.5, after=1.0), TEXT)
    assert problem == ""
    assert len(clip) / config.SAMPLE_RATE == pytest.approx(4.3, abs=0.1)
    assert np.sqrt((clip**2).mean()) == pytest.approx(read_aloud.LEVEL, rel=0.1)


def test_click_of_the_key_is_left_out():
    clip, _ = read_aloud.clean_take(take(click=True), TEXT)
    assert len(clip) / config.SAMPLE_RATE == pytest.approx(4.3, abs=0.1)


@pytest.mark.parametrize(
    "wave, word",
    [
        (take(speech=0.2, before=0.1, after=0.1), "short"),
        (take(strength=1.5), "loud"),
        (take(strength=0.005), "nothing"),
        (take(speech=1.5), "missing"),
        (take(speech=14), "long"),
    ],
)
def test_bad_takes_say_what_to_do(wave, word):
    clip, problem = read_aloud.clean_take(wave, TEXT)
    assert clip is None and word in problem


def test_half_rate_removes_what_is_too_high():
    t = np.arange(RATE) / RATE
    low, high = (read_aloud.half_rate(np.sin(2 * np.pi * f * t))[500:-500] for f in (1000, 15000))
    assert np.sqrt((low**2).mean()) == pytest.approx(0.707, abs=0.01)
    assert np.sqrt((high**2).mean()) < 0.01


def test_test_sentences_never_reach_the_training(work):
    (work / "reading.txt").write_text("First one.\n* Only for the test.\nSecond one.\n", encoding="utf-8")
    config.REAL.mkdir()
    lines = read_aloud.load_lines("en")
    assert read_aloud.missing(lines) == [0, 1, 2]
    for line in lines:
        sf.write(str(line.file), np.zeros(48000), config.SAMPLE_RATE)
    read_aloud.save_lists(lines)
    clips = json.loads(config.CLIP_LIST.read_text(encoding="utf-8"))
    assert [c["text"] for c in clips] == ["First one.", "Second one."]
    assert (work / "test_sentences.txt").read_text(encoding="utf-8") == "Only for the test.\n"
    assert (config.REAL / "0.wav").exists() and not read_aloud.missing(lines)


def test_a_muffled_microphone_is_noticed():
    noise = np.random.default_rng(3).normal(0, 0.1, 48000)
    spectrum = np.fft.rfft(noise)
    spectrum[np.fft.rfftfreq(48000, 1 / config.SAMPLE_RATE) > 8000] *= 0.001
    assert read_aloud.hears_high_sounds(noise)
    assert not read_aloud.hears_high_sounds(np.fft.irfft(spectrum))


def test_every_microphone_is_listed_once():
    class Sound:
        devices = [
            {"name": "Speakers", "max_input_channels": 0, "hostapi": 0},
            {"name": "Headset", "max_input_channels": 1, "hostapi": 0},
            {"name": "Laptop", "max_input_channels": 2, "hostapi": 0},
            {"name": "Laptop", "max_input_channels": 2, "hostapi": 1},
        ]

        def query_devices(self, kind=None):
            return self.devices[2] if kind else self.devices

    assert read_aloud.microphones(Sound()) == [(2, "Laptop"), (1, "Headset")]
