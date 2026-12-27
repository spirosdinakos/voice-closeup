"""One-button voice recorder. Talk or read aloud; each session is saved as one WAV in recordings.
It writes to disk while you talk, so a crash loses about a second. Nothing is uploaded.
Needs: pip install sounddevice soundfile numpy"""

import contextlib
import datetime
import queue
import threading
import time
import tkinter as tk

import numpy as np
import sounddevice as sd
import soundfile as sf

from .config import RECORDINGS as RAW

SR = 48000


def total_minutes():
    """How much has been recorded so far."""
    s = 0.0
    for f in RAW.glob("*.wav"):
        with contextlib.suppress(Exception):
            s += sf.info(str(f)).duration
    return s / 60


class App:
    """A small window with one button, a level meter and the minutes collected."""

    def __init__(self, root):
        """Build the window."""
        self.root = root
        self.rec = False
        self.q = queue.Queue()
        self.level = 0.0
        root.title("Voice recorder")
        root.attributes("-topmost", True)
        root.resizable(False, False)
        dev = sd.query_devices(kind="input")["name"]
        tk.Label(root, text=f"Microphone: {dev}", font=("Segoe UI", 9)).pack(padx=12, pady=(10, 2))
        self.btn = tk.Button(
            root,
            text="●  Start recording",
            font=("Segoe UI", 16, "bold"),
            width=18,
            bg="#2e7d32",
            fg="white",
            activebackground="#1b5e20",
            command=self.toggle,
        )
        self.btn.pack(padx=12, pady=8)
        self.meter = tk.Canvas(root, width=260, height=12, bg="#222", highlightthickness=0)
        self.meter.pack(pady=2)
        self.bar = self.meter.create_rectangle(0, 0, 0, 12, fill="#66bb6a", width=0)
        self.info = tk.Label(root, text="", font=("Segoe UI", 10))
        self.info.pack(padx=12, pady=(4, 10))
        self.collected = total_minutes()
        self.show()
        self.tick()

    def show(self, extra=""):
        """Show the collected minutes, and a second line if there is one."""
        self.info.config(text=f"Collected so far: {self.collected:.1f} min" + extra)

    def callback(self, data, frames, t, status):
        """Called by the microphone many times a second. It must be quick, so it only passes the sound on."""
        self.level = float(np.sqrt((data**2).mean()))
        if self.rec:
            self.q.put(data.copy())

    def writer(self, path):
        """Runs in its own thread and writes the sound to disk while the person speaks."""
        with sf.SoundFile(str(path), "w", SR, 1, "PCM_16") as f:
            while self.rec or not self.q.empty():
                try:
                    f.write(self.q.get(timeout=0.2))
                    f.flush()
                except queue.Empty:
                    pass

    def toggle(self):
        """The button: start a new file, or finish the current one."""
        if not self.rec:
            self.path = RAW / f"{datetime.datetime.now():%Y%m%d_%H%M%S}.wav"
            self.rec = True
            self.t0 = time.time()
            self.th = threading.Thread(target=self.writer, args=(self.path,), daemon=True)
            self.th.start()
            self.btn.config(text="■  Stop", bg="#c62828", activebackground="#8e0000")
        else:
            self.rec = False
            self.th.join()
            self.collected += (time.time() - self.t0) / 60
            self.btn.config(text="●  Start recording", bg="#2e7d32", activebackground="#1b5e20")
            self.show(f"\nSaved: {self.path.name}")

    def tick(self):
        """Move the level meter and the clock, ten times a second."""
        w = min(260, int(self.level * 260 * 8))
        self.meter.coords(self.bar, 0, 0, w, 12)
        self.meter.itemconfig(self.bar, fill="#ef5350" if w > 240 else "#66bb6a")
        if self.rec:
            s = int(time.time() - self.t0)
            self.show(f"\nRecording: {s // 60:02d}:{s % 60:02d}")
        self.root.after(100, self.tick)


def main():
    """Open the window and the microphone."""
    RAW.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    app = App(root)
    stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=app.callback)
    stream.start()

    def close():
        """Finish the recording before the window closes."""
        if app.rec:
            app.toggle()
        stream.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()
