"""Write anything and hear it in the trained voice. Every recording is saved in the said folder.

Needs: pip install sounddevice
"""

import re
import threading
import traceback

import numpy as np
import soundfile as sf

from . import audio, config, text
from . import model as chatterbox
from .compare import versions
from .permission import need_permission

LONGEST = 220  # letters in one go: with longer texts Chatterbox starts to skip words
PAUSE = 0.35  # seconds of silence between two parts
WELCOME = {
    "el": "Γεια σας! Αυτή είναι η φωνή μου, αλλά δεν τα είπα εγώ. Γράψτε κάτι δικό σας, και θα το ακούσετε.",
    "en": "Hello! This is my voice, but I never said this. Write something of your own, and you will hear it.",
}


def parts(written: str) -> list[str]:
    """Whole sentences, joined until a part is long enough. A sentence is only cut if it is too long by itself."""
    out: list[str] = []
    for paragraph in written.splitlines():
        for sentence in re.findall(r"[^.!?;…]+[.!?;…]*", paragraph):
            for piece in _shorten(sentence.strip()):
                # A new line in the text always starts a new part, so the voice makes a pause there.
                if out and out[-1] and len(out[-1]) + len(piece) < LONGEST:
                    out[-1] += " " + piece
                else:
                    out.append(piece)
        out.append("")
    return [p for p in out if re.search(r"\w", p)]


def _shorten(sentence: str) -> list[str]:
    """Cut a very long sentence at a comma, or else between two words."""
    out = []
    while len(sentence) > LONGEST:
        cut = max(sentence.rfind(",", 0, LONGEST), 0) or max(sentence.rfind(" ", 0, LONGEST), 0) or LONGEST - 1
        out.append(sentence[: cut + 1].strip())
        sentence = sentence[cut + 1 :].strip()
    return [*out, sentence] if sentence else out


class Speaker:
    """Keeps one version of the voice loaded, and says texts with it."""

    def __init__(self) -> None:
        """Nothing is loaded before the first text."""
        self.settings = config.load_settings()
        self.model, self.version, self.count = None, None, 0
        self.folder = config.WORK / "said"
        self.folder.mkdir(exist_ok=True)

    def say(self, written: str, version: tuple, report=print) -> np.ndarray:
        """Say a text of any length. The seed changes every time, so the same text gives a new take."""
        if version != self.version:
            report("Loading this version of the voice...")
            self.model = None  # the old one must leave the graphics card first
            self.model = chatterbox.load(version[1], version[2])
            self.version = version
        waves, todo = [], parts(written)
        for i, part in enumerate(todo, 1):
            report(f"Speaking, part {i} of {len(todo)}...")
            ready = text.prepare(part, self.settings.language)
            wave = chatterbox.speak(self.model, ready, self.settings.seed + self.count, self.settings)
            waves += [audio.trim_end(wave), np.zeros(int(PAUSE * config.SAMPLE_RATE), dtype=np.float32)]
        self.count += 1
        sound = np.concatenate(waves)
        self.save(sound, written, version[0])
        return sound

    def save(self, sound: np.ndarray, written: str, name: str) -> None:
        """Save the recording under the next free number, and note what it says."""
        number = 1 + max((int(f.stem) for f in self.folder.glob("*.wav") if f.stem.isdigit()), default=0)
        sf.write(str(self.folder / f"{number:03d}.wav"), sound, config.SAMPLE_RATE)
        with open(self.folder / "said.txt", "a", encoding="utf-8") as notes:
            notes.write(f"{number:03d}  [{name}]  {' '.join(written.split())}\n")


class Window:
    """A box to write in, a list of versions, and a button."""

    def __init__(self, root, speaker: Speaker, choices: list[tuple], play) -> None:
        """Build the window. The version with the most training is chosen at the start."""
        import tkinter as tk
        from tkinter import ttk

        self.root, self.speaker, self.choices, self.play = root, speaker, choices, play
        self.message, self.busy, self.sound = "Write something and press the button.", False, None
        root.title("Say it")
        root.configure(bg="#f5f8f9")
        self.box = tk.Text(root, font=("Segoe UI", 16), height=6, wrap="word", padx=14, pady=12, undo=True)
        self.box.insert("1.0", WELCOME.get(speaker.settings.language, WELCOME["en"]))
        self.box.pack(fill="both", expand=True, padx=20, pady=(20, 10))
        self.version = ttk.Combobox(root, values=[c[0] for c in choices], state="readonly", font=("Segoe UI", 11))
        self.version.current(len(choices) - 1)
        self.version.pack(fill="x", padx=20)
        row = tk.Frame(root, bg="#f5f8f9")
        row.pack(pady=12)
        style = {"font": ("Segoe UI", 14, "bold"), "fg": "white", "width": 16}
        self.button = tk.Button(row, text="Say it", bg="#2e7d32", command=self.start, **style)
        self.button.pack(side="left", padx=8)
        tk.Button(row, text="Play again", bg="#51646d", command=self.again, **style).pack(side="left", padx=8)
        self.status = tk.Label(root, font=("Segoe UI", 11), bg="#f5f8f9", fg="#51646d", wraplength=800)
        self.status.pack(pady=(0, 14))
        root.bind("<Control-Return>", self.shortcut)
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
        self.tick()

    def shortcut(self, event) -> str:
        """Ctrl+Enter does the same as the button."""
        self.start()
        return "break"  # so that the text box does not add a new line

    def start(self) -> None:
        """Speak in the background, so the window does not freeze."""
        written = self.box.get("1.0", "end").strip()
        if self.busy or not parts(written):
            return
        self.busy = True
        threading.Thread(target=self.work, args=(written, self.choices[self.version.current()]), daemon=True).start()

    def work(self, written: str, version: tuple) -> None:
        """The slow part. It only changes plain values: the window itself belongs to the main thread."""
        try:
            self.sound = self.speaker.say(written, version, self.report)
            self.report(f"Saved in {self.speaker.folder}")
            self.play(self.sound)
        except Exception as error:
            traceback.print_exc()
            self.report(f"It did not work: {error}")
        finally:
            self.busy = False

    def report(self, message: str) -> None:
        """Remember what to show under the buttons."""
        self.message = message

    def again(self) -> None:
        """Play the last recording once more."""
        if self.sound is not None and not self.busy:
            self.play(self.sound)

    def tick(self) -> None:
        """Bring the window up to date, ten times a second."""
        self.status.config(text=self.message)
        self.button.config(state="disabled" if self.busy else "normal")
        self.root.after(100, self.tick)


def main() -> None:
    """Open the window."""
    need_permission()
    import tkinter as tk

    import sounddevice as sd

    root = tk.Tk()
    Window(root, Speaker(), versions(), lambda sound: sd.play(sound, config.SAMPLE_RATE))
    root.mainloop()
