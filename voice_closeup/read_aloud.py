"""Step 0. Read sentences aloud, one at a time. Every sentence becomes one clip.

The window knows the text before you say it, so there are no subtitles to fit and nothing to cut. Five minutes are
enough for a demo. For a voice you want to keep using, record an hour or more with record-yourself.
Nothing is uploaded. Needs: pip install sounddevice
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, config
from .permission import need_permission

TEXTS = Path(__file__).parent / "reading"
MICROPHONE_RATE = 48_000
LEVEL = 0.07  # every clip gets this strength, so moving closer to the microphone does not matter
MUFFLED = (
    "Saved, but this microphone leaves out the high sounds, so the voice will sound blurred. "
    "Bluetooth headsets often do this. Choose another one below, then press the left arrow to read it again."
)
EDGE = 0.15  # seconds of quiet that stay around the speech


@dataclass(frozen=True)
class Line:
    """One sentence to read. `test` sentences are only for the comparison, the training never hears them."""

    id: str
    text: str
    test: bool

    @property
    def file(self) -> Path:
        """Where its recording goes."""
        return (config.REAL if self.test else config.CLIPS) / f"{self.id}.wav"


def load_lines(language: str) -> list[Line]:
    """The sentences of one language: your own from reading.txt in the work folder, or the ones that come along."""
    own = config.WORK / "reading.txt"
    file = own if own.exists() else TEXTS / f"{language}.txt"
    if not file.exists():
        raise SystemExit(f"No sentences for '{language}'. Write your own in {own}, one per line.")
    lines, tests = [], 0
    for raw in file.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("*"):
            lines.append(Line(str(tests), text.lstrip("* "), True))
            tests += 1
        else:
            lines.append(Line(f"A{len(lines) - tests:03d}", text, False))
    return lines


def half_rate(wave: np.ndarray) -> np.ndarray:
    """48 kHz to 24 kHz. The filter first removes what is too high, or it would come back as a false tone."""
    n = np.arange(-63, 64)
    taps = np.sinc(n * 0.48) * np.blackman(len(n))
    return np.convolve(wave, taps / taps.sum(), "same")[::2].astype(np.float32)


def clean_take(wave: np.ndarray, text: str) -> tuple[np.ndarray | None, str]:
    """The finished clip and "", or None and what to do better. `wave` is the raw microphone sound."""
    if len(wave) < MICROPHONE_RATE:
        return None, "Too short. Press Space, read the whole sentence, press Space again."
    peak = float(np.abs(wave).max())
    if peak > 0.99:
        return None, "Too loud, the sound is cut off. Move back a little."
    if peak < 0.02:
        return None, "I hear almost nothing. Is this the right microphone?"
    wave = half_rate(wave)
    level = audio.frame_rms(wave, 0.02)
    floor, loud = np.percentile(level, 5), np.percentile(level, 90)
    if loud < 5 * floor:
        return None, "Too much noise, or no pause around the sentence. Wait a moment before and after you read."
    # Speech is where the sound stays up for 0.06 s or more. A click of a key is shorter.
    speech = [r for r in audio.runs(level > max(3 * floor, 0.05 * loud)) if r[1] - r[0] >= 3]
    if not speech:
        return None, "I hear no speech. Please read it again."
    first = max(0, int((speech[0][0] * 0.02 - EDGE) * config.SAMPLE_RATE))
    clip = wave[first : int((speech[-1][1] * 0.02 + EDGE) * config.SAMPLE_RATE)].copy()
    speed = len(text) / (len(clip) / config.SAMPLE_RATE)
    if speed > 25:
        return None, "Part of the sentence is missing. Please read all of it."
    if speed < 6:
        return None, "That took very long. Read it again, without long pauses."
    fade = np.linspace(0, 1, 240, dtype=np.float32)
    clip[:240] *= fade
    clip[-240:] *= fade[::-1]
    return audio.match_level(clip, LEVEL), ""


def hears_high_sounds(clip: np.ndarray) -> bool:
    """False if the microphone sends nothing above 8 kHz, like most Bluetooth headsets. "S" gets blurred by that."""
    size = 960
    window = np.hanning(size)
    frames = [clip[i : i + size] * window for i in range(0, len(clip) - size, size // 2)]
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
    pitch = np.fft.rfftfreq(size, 1 / config.SAMPLE_RATE)
    below, above = (power[(pitch >= a) & (pitch < b)].mean() + 1e-12 for a, b in ((5000, 7500), (8500, 11000)))
    return bool(10 * np.log10(above / below) > -25)


def microphones(sd) -> list[tuple[int, str]]:
    """The microphones of this computer, the usual one first. Windows lists each one several times: once is enough."""
    usual = sd.query_devices(kind="input")
    found = [
        (number, device["name"])
        for number, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0 and device["hostapi"] == usual["hostapi"]
    ]
    return sorted(found, key=lambda m: m[1] != usual["name"])


def missing(lines: list[Line]) -> list[int]:
    """The numbers of the sentences that have no recording yet."""
    return [i for i, line in enumerate(lines) if not line.file.exists()]


def save_lists(lines: list[Line]) -> None:
    """Write the clip list for the next steps, and the test sentences for the comparison."""
    clips = [
        {"id": line.id, "text": line.text, "seconds": round(sf.info(str(line.file)).duration, 2)}
        for line in lines
        if not line.test and line.file.exists()
    ]
    config.CLIP_LIST.write_text(json.dumps(clips, ensure_ascii=False, indent=1), encoding="utf-8")
    tests = [line.text for line in lines if line.test]
    if tests:
        (config.WORK / "test_sentences.txt").write_text("\n".join(tests) + "\n", encoding="utf-8")
    print(f"{len(clips)} clips, {sum(c['seconds'] for c in clips) / 60:.1f} minutes. Next: check")


class Reader:
    """The window: a sentence in large letters, a level meter, and one key for everything."""

    def __init__(self, root, lines: list[Line], names: list[str], choose) -> None:
        """Build the window and show the first sentence without a recording. `choose` opens another microphone."""
        import tkinter as tk
        from tkinter import ttk

        self.root, self.lines, self.parts = root, lines, []
        self.recording, self.level = False, 0.0
        self.at = (missing(lines) or [0])[0]
        root.title("Read aloud")
        root.geometry("900x480")
        root.configure(bg="#f5f8f9")
        self.top = tk.Label(root, font=("Segoe UI", 11), bg="#f5f8f9", fg="#51646d")
        self.top.pack(pady=(18, 0))
        self.sentence = tk.Label(root, font=("Segoe UI", 24), bg="#f5f8f9", fg="#1c2b33", wraplength=820)
        self.sentence.pack(expand=True, padx=30)
        self.state = tk.Label(root, font=("Segoe UI", 15, "bold"), bg="#f5f8f9")
        self.state.pack()
        self.note = tk.Label(root, font=("Segoe UI", 12), bg="#f5f8f9", fg="#b3261e", wraplength=820)
        self.note.pack(pady=6)
        self.meter = tk.Canvas(root, width=400, height=12, bg="#d5dfe3", highlightthickness=0)
        self.meter.pack()
        self.bar = self.meter.create_rectangle(0, 0, 0, 12, fill="#2e7d32", width=0)
        self.names = ttk.Combobox(root, values=names, state="readonly", width=60, font=("Segoe UI", 10))
        self.names.current(0)
        self.names.pack(pady=(12, 0))
        self.names.bind("<<ComboboxSelected>>", lambda event: self.change(choose))
        help_text = "Space: start and stop     Left arrow: read the last one again"
        tk.Label(root, text=help_text, font=("Segoe UI", 10), bg="#f5f8f9", fg="#51646d").pack(pady=10)
        root.focus_set()
        root.bind("<space>", lambda event: self.toggle())
        root.bind("<Left>", lambda event: self.back())
        self.show()
        self.tick()

    def hear(self, data, frames, time, status) -> None:
        """Called by the microphone many times a second. It must be quick, so it only keeps the sound."""
        self.level = float(np.abs(data).max())
        if self.recording:
            self.parts.append(data[:, 0].copy())

    def change(self, choose) -> None:
        """Another microphone was chosen in the list."""
        self.recording, problem = False, ""
        try:
            choose(self.names.current())
        except Exception as error:  # the microphone may be unplugged, or in use by another program
            problem = f"This microphone does not open: {error}"
        self.show(problem)
        self.root.focus_set()  # otherwise the Space key opens the list again

    def show(self, note: str = "") -> None:
        """Show the current sentence, or that everything is done."""
        left = len(missing(self.lines))
        self.note.config(text=note)
        if not left:
            self.top.config(text=f"{len(self.lines)} of {len(self.lines)}")
            self.sentence.config(text="All done, thank you!")
            self.state.config(text="Close this window to go on.", fg="#2e7d32")
            return
        self.top.config(text=f"Sentence {self.at + 1} of {len(self.lines)}   ({left} left)")
        self.sentence.config(text=self.lines[self.at].text)
        self.state.config(text="Press Space, then read", fg="#51646d")

    def toggle(self) -> None:
        """Space: start recording, or stop, check the take and go to the next sentence."""
        if not self.recording:
            if not missing(self.lines):
                return
            self.parts, self.recording = [], True
            self.note.config(text="")
            self.state.config(text="●  Recording. Press Space when you have finished", fg="#c62828")
            return
        self.recording = False
        line = self.lines[self.at]
        wave = np.concatenate(self.parts) if self.parts else np.zeros(0, dtype=np.float32)
        clip, problem = clean_take(wave, line.text)
        if clip is None:
            self.show(problem)
            return
        sf.write(str(line.file), clip, config.SAMPLE_RATE)
        todo = missing(self.lines)
        if todo:
            self.at = next((i for i in todo if i > self.at), todo[0])
        self.show("" if hears_high_sounds(clip) else MUFFLED)

    def back(self) -> None:
        """Left arrow: throw away the recording before this one and read it again."""
        if self.recording:
            return
        done = [i for i, line in enumerate(self.lines) if line.file.exists()]
        if done:
            self.at = max([i for i in done if i < self.at] or done) if missing(self.lines) else done[-1]
            self.lines[self.at].file.unlink()
            self.show()

    def tick(self) -> None:
        """Move the level meter, about twelve times a second."""
        self.meter.coords(self.bar, 0, 0, min(400, int(self.level * 400)), 12)
        self.meter.itemconfig(self.bar, fill="#c62828" if self.level > 0.95 else "#2e7d32")
        self.root.after(80, self.tick)


def main() -> None:
    """Open the window, and write the lists when it closes."""
    need_permission()
    lines = load_lines(config.load_settings().language)
    config.CLIPS.mkdir(parents=True, exist_ok=True)
    config.REAL.mkdir(parents=True, exist_ok=True)
    if missing(lines):
        import tkinter as tk

        import sounddevice as sd

        root = tk.Tk()
        found, streams = microphones(sd), []

        def choose(number: int) -> None:
            """Open one microphone and close the one before it."""
            while streams:
                streams.pop().close()
            settings = {"samplerate": MICROPHONE_RATE, "channels": 1, "dtype": "float32"}
            streams.append(sd.InputStream(device=found[number][0], callback=reader.hear, **settings))
            streams[0].start()

        reader = Reader(root, lines, [name for _, name in found], choose)
        reader.change(choose)
        root.mainloop()
        while streams:
            streams.pop().close()
    left = len(missing(lines))
    if left:
        raise SystemExit(f"{left} sentences left. Everything you read is saved. Start again to go on.")
    save_lists(lines)
