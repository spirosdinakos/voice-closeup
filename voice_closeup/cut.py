"""Step 1. Cut recordings into clips that hold whole sentences.

Subtitles say roughly where a sentence is. The exact start and end are found in the sound, in the real pause.
A sentence without a clear pause on both sides is left out: half words teach a voice to stop in the middle.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, config, subtitles, whisper_subtitles
from .permission import need_permission

MEDIA = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".mkv", ".webm"}
MIN_SECONDS, MAX_SECONDS = 2.0, 16.0
MAX_GAP = 1.5  # a longer silence between two subtitles always ends a clip
ENOUGH = 6.0  # keep joining short sentences until a clip has about this many seconds
SENTENCE_END = re.compile(r"[.!?;…»]\s*$")
FRAMES = 100  # loudness frames per second


@dataclass
class Span:
    """One or more whole sentences, with the subtitle times around them."""

    start: float
    end: float
    text: str
    before: float  # end of the subtitle before
    after: float  # start of the subtitle after


def group_sentences(cues: list[tuple[float, float, str]]) -> list[Span]:
    """Join subtitle lines into spans that start after a sentence end and stop at a sentence end."""
    spans: list[Span] = []
    current: list[int] = []
    # False after a broken sentence: what follows would start in the middle of a thought.
    starts_clean = True

    def close(clean: bool) -> None:
        """End the current span. Keep it only if it starts and ends at a sentence border."""
        nonlocal starts_clean
        if current and clean and starts_clean:
            first, last = current[0], current[-1]
            seconds = cues[last][1] - cues[first][0]
            if MIN_SECONDS <= seconds <= MAX_SECONDS:
                spans.append(
                    Span(
                        start=cues[first][0],
                        end=cues[last][1],
                        text=" ".join(cues[i][2] for i in current),
                        before=cues[first - 1][1] if first else 0.0,
                        after=cues[last + 1][0] if last + 1 < len(cues) else cues[last][1] + 1.0,
                    )
                )
        starts_clean = clean
        current.clear()

    for i, (start, end, text) in enumerate(cues):
        if current and start - cues[current[-1]][1] > MAX_GAP:
            close(clean=bool(SENTENCE_END.search(cues[current[-1]][2])))
        current.append(i)
        seconds = end - cues[current[0]][0]
        if SENTENCE_END.search(text) and (seconds >= ENOUGH or (i + 1 < len(cues) and cues[i + 1][0] - end > 0.6)):
            close(clean=True)
        elif seconds > MAX_SECONDS:
            close(clean=bool(SENTENCE_END.search(text)))
    close(clean=bool(cues) and bool(SENTENCE_END.search(cues[-1][2])))
    return spans


def cut_span(wave: np.ndarray, level: np.ndarray, span: Span) -> tuple[np.ndarray | None, str]:
    """The clip and "", or None and the reason why it cannot be used. `level` is the loudness, 100 values a second."""

    def frame(seconds: float) -> int:
        """Seconds to frame number."""
        return int(round(seconds * FRAMES))

    around = level[max(0, frame(span.start) - 100) : frame(span.end) + 100]
    if len(around) < 100:
        return None, "too short"
    # What counts as silence depends on the recording, so it is measured around each sentence.
    floor, loud = np.percentile(around, 5), np.percentile(around, 90)
    if loud - floor < 15:
        return None, "noisy"
    quiet = level < min(floor + 0.35 * (loud - floor), loud - 22)

    # The start: the pause of 0.12 s or more that ends closest to the subtitle start.
    a0, a1 = max(frame(span.before) - 5, frame(span.start) - 60, 0), frame(span.start) + 35
    pauses = [p for p in audio.runs(quiet[a0:a1]) if p[1] - p[0] >= 12 and p[1] < a1 - a0]
    if not pauses:
        return None, "no pause before it"
    pause = min(pauses, key=lambda p: abs(a0 + p[1] - frame(span.start)))
    speech_start, lead = a0 + pause[1], min(8, pause[1] - pause[0])

    # The end: the pause of 0.15 s or more that starts closest to the subtitle end.
    b0, b1 = max(0, frame(span.end) - 35), min(frame(span.after) + 10, frame(span.end) + 90, len(level))
    pauses = [p for p in audio.runs(quiet[b0:b1]) if p[1] - p[0] >= 15 and p[0] > 0]
    if not pauses:
        return None, "no pause after it"
    pause = min(pauses, key=lambda p: abs(b0 + p[0] - frame(span.end)))
    speech_stop, tail = b0 + pause[0], min(20, pause[1] - pause[0])
    if speech_stop <= speech_start:
        return None, "too short"

    clip = _shorten_pauses(wave, quiet, speech_start - lead, speech_start, speech_stop, speech_stop + tail)
    seconds = len(clip) / config.SAMPLE_RATE
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        return None, "length"
    if not 8 <= len(span.text) / seconds <= 23:
        return None, "text does not fit the time"
    return clip, ""


def _shorten_pauses(
    wave: np.ndarray, quiet: np.ndarray, begin: int, speech_start: int, speech_stop: int, finish: int
) -> np.ndarray:
    """Keep 0.45 s of every longer pause inside the clip, with soft joins."""
    hop = config.SAMPLE_RATE // FRAMES
    pieces, position = [], begin
    for first, last in audio.runs(quiet[speech_start:speech_stop]):
        if last - first > 55:
            pieces.append((position, speech_start + first + 25))
            position = speech_start + last - 20
    pieces.append((position, finish))

    fade = np.linspace(0, 1, 120, dtype=np.float32)
    out = []
    for first, last in pieces:
        piece = wave[first * hop : last * hop].copy()
        piece[:120] *= fade
        piece[-120:] *= fade[::-1]
        out.append(piece)
    return np.concatenate(out)


def cut_recording(media: Path, cues: list[tuple[float, float, str]], prefix: str) -> tuple[list[dict], dict[str, int]]:
    """Write the clips of one recording. Returns their list and how many were left out, by reason."""
    wave = audio.decode(media)
    level = np.convolve(audio.loudness_db(wave), np.ones(3) / 3, "same")
    clips, left_out = [], {}
    for number, span in enumerate(group_sentences(cues)):
        clip, reason = cut_span(wave, level, span)
        if clip is None:
            left_out[reason] = left_out.get(reason, 0) + 1
            continue
        name = f"{prefix}_{number:05d}"
        sf.write(config.CLIPS / f"{name}.wav", clip, config.SAMPLE_RATE)
        clips.append({"id": name, "text": span.text, "seconds": round(len(clip) / config.SAMPLE_RATE, 2)})
    return clips, left_out


def main(transcribe: bool = False) -> None:
    """Cut every recording in the recordings folder and save the list of clips."""
    need_permission()
    settings = config.load_settings()
    config.RECORDINGS.mkdir(parents=True, exist_ok=True)
    config.CLIPS.mkdir(parents=True, exist_ok=True)
    recordings = sorted(f for f in config.RECORDINGS.iterdir() if f.suffix.lower() in MEDIA)
    if not recordings:
        raise SystemExit(f"Put recordings in {config.RECORDINGS}")

    clips = []
    for number, media in enumerate(recordings, 1):
        file = subtitles.find_for(media)
        if file is None and not transcribe:
            print(f"{media.name}: no subtitles, skipped (add --transcribe)")
            continue
        if file is None:
            file = media.with_suffix(".vtt")
            subtitles.save_vtt(whisper_subtitles.transcribe(media, settings.language, "best"), file)
        found, left_out = cut_recording(media, subtitles.read(file), f"R{number:02d}")
        clips += found
        print(f"{media.name}: {len(found)} clips, left out {left_out or 'none'}")
    config.CLIP_LIST.write_text(json.dumps(clips, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(clips)} clips, {sum(c['seconds'] for c in clips) / 3600:.2f} hours. Next: check")
