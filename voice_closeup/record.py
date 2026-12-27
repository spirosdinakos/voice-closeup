"""Step 7. Record a long script without listening to every line.

1. Record every sentence once.   2. Whisper listens.   3. Record the doubtful ones again, twice.
4. Whisper listens again.        5. Keep the best take of each sentence, and list the ones a person should hear.
"""

import csv
import hashlib
import html
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, config, text
from . import model as chatterbox
from .permission import need_permission
from .trainer import best_save, list_saves

TAKES = 3


@dataclass
class Verdict:
    """How good a take is, and what is wrong with it."""

    score: float  # 0 to 100
    problems: list[str]


def key(sentence: str) -> str:
    """File name of a sentence. Study Close-Up uses the same names, so its video builder finds the recordings."""
    return hashlib.md5(" ".join(sentence.split()).encode("utf-8")).hexdigest()[:16]


def read_script(path: Path) -> list[str]:
    """One sentence per line (.txt), or a Study Close-Up video script (.json)."""
    if path.suffix.lower() == ".json":
        scenes = json.loads(path.read_text(encoding="utf-8"))["scenes"]
        lines = [line for scene in scenes for line in scene.get("say", [])]
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    return list(dict.fromkeys(line.strip() for line in lines if line.strip()))


def read_say_as() -> dict[str, str]:
    """say_as.csv in the work folder: a word, and how to spell it so that the voice says it right."""
    file = config.WORK / "say_as.csv"
    if not file.exists():
        return {}
    with open(file, encoding="utf-8", newline="") as handle:
        return {row[0].strip().lower(): row[1].strip() for row in csv.reader(handle) if len(row) >= 2}


def judge(sentence: str, heard: str, wave: np.ndarray, say_as: dict[str, str]) -> Verdict:
    """Compare by sound, so spelling does not count, and look at the pauses and the speed."""
    want, got = text.sounds(sentence, say_as), text.sounds(heard, say_as)
    if not want or not got:
        return Verdict(0.0, ["nothing heard"])
    match, edge = text.similarity(want, got), min(12, len(want))
    pace = audio.speech_end(wave) / len(sentence)
    checks = {
        "different words": match < 0.95,
        "words missing": len(got) < 0.85 * len(want),
        "extra words": len(got) > 1.15 * len(want),
        "beginning": text.similarity(want[:edge], got[:edge]) < 0.6,
        "ending": text.similarity(want[-edge:], got[-edge:]) < 0.6,
        "long pause": audio.longest_pause(wave) > 1.3,
        "too fast": pace < 0.04,
        "too slow": pace > 0.115,
    }
    problems = [name for name, found in checks.items() if found]
    return Verdict(round(100 * match - 8 * len(problems), 1), problems)


def best_take(verdicts: dict[int, Verdict]) -> int:
    """A take without problems wins, then the higher score, then the earlier take."""
    return max(verdicts, key=lambda take: (not verdicts[take].problems, verdicts[take].score, -take))


class Recorder:
    """Keeps the takes of one script and what Whisper heard in them. Everything is saved, so it can be stopped."""

    def __init__(self, script: list[str], settings: config.Settings) -> None:
        """Prepare the folders and load what was heard in an earlier run."""
        self.script, self.settings, self.say_as = script, settings, read_say_as()
        self.takes = config.NARRATION / "takes"
        self.takes.mkdir(parents=True, exist_ok=True)
        self.heard_file = self.takes / "heard.json"
        self.heard = json.loads(self.heard_file.read_text(encoding="utf-8")) if self.heard_file.exists() else {}

    def path(self, sentence: str, take: int) -> Path:
        """Where a take is saved."""
        return self.takes / f"{key(sentence)}_{take}.flac"

    def record(self, sentences: list[str], takes: list[int], load) -> None:
        """Record the takes that do not exist yet. `load` gives the model, and is only called if there is work."""
        todo = [(s, t) for t in takes for s in sentences if not self.path(s, t).exists()]
        print(f"{len(todo)} takes to record")
        if not todo:
            return
        model = load()
        for i, (sentence, take) in enumerate(todo, 1):
            ready = text.prepare(sentence, self.settings.language, self.say_as)
            # Every take has its own seed. The same seed would only repeat the same mistake.
            wave = audio.trim_end(chatterbox.speak(model, ready, self.settings.seed + 100 * take, self.settings))
            temporary = self.path(sentence, take).with_suffix(".part")
            sf.write(temporary, wave, config.SAMPLE_RATE, format="FLAC")
            # The final name appears only when the file is complete, so a stop never leaves half a take.
            temporary.replace(self.path(sentence, take))
            if i % 10 == 0 or i == len(todo):
                print(f"  {i} of {len(todo)}", flush=True)

    def listen(self, new_listener) -> None:
        """Let Whisper write down every take that it has not heard yet."""
        names = [self.path(s, t).stem for s in self.script for t in range(1, TAKES + 1) if self.path(s, t).exists()]
        todo = [n for n in names if n not in self.heard]
        print(f"{len(todo)} takes to check")
        if not todo:
            return
        listener = new_listener()
        for i in range(0, len(todo), 24):
            batch = todo[i : i + 24]
            waves = [audio.read(self.takes / f"{name}.flac") for name in batch]
            self.heard |= dict(zip(batch, listener.hear(waves)))
            self.heard_file.write_text(json.dumps(self.heard, ensure_ascii=False, indent=1), encoding="utf-8")

    def verdicts(self, sentence: str) -> dict[int, Verdict]:
        """The verdict on every take of one sentence."""
        out = {}
        for take in range(1, TAKES + 1):
            path = self.path(sentence, take)
            if path.exists():
                out[take] = judge(sentence, self.heard[path.stem], audio.read(path), self.say_as)
        return out

    def finish(self) -> list[tuple[str, Verdict]]:
        """Copy the best take of each sentence to the narration folder. Returns the ones that still look doubtful."""
        doubtful = []
        for sentence in self.script:
            verdicts = self.verdicts(sentence)
            take = best_take(verdicts)
            (config.NARRATION / f"{key(sentence)}.flac").write_bytes(self.path(sentence, take).read_bytes())
            if verdicts[take].problems:
                doubtful.append((sentence, verdicts[take]))
        return doubtful


def write_report(doubtful: list[tuple[str, Verdict]], total: int) -> None:
    """A page with only the doubtful sentences, so a person listens to a few and not to all."""
    rows = "".join(
        f"<p><b>{html.escape(', '.join(v.problems))}</b><br>{html.escape(s)}<br>"
        f'<audio controls preload="none" src="{key(s)}.flac"></audio></p>'
        for s, v in doubtful
    )
    (config.NARRATION / "report.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>Report</title><h1>{len(doubtful)} of {total} to listen to</h1>'
        f"<p>Whisper makes mistakes too, so many of these are fine.</p>{rows}",
        encoding="utf-8",
    )


def main(script: Path, load=None, new_listener=None) -> None:
    """Record a script from start to end. The tests give their own `load` and `new_listener`."""
    need_permission()
    settings = config.load_settings()

    def load_trained():
        """Chatterbox with the newest voice save and the best sound save."""
        voices = list_saves(config.VOICE_SAVES)
        return chatterbox.load(voices[-1] if voices else None, best_save(config.SOUND_SAVES))

    def load_whisper():
        """Whisper, loaded only when there is something to hear."""
        from .whisper import Listener

        return Listener(settings.whisper_model, settings.language)

    load, new_listener = load or load_trained, new_listener or load_whisper
    recorder = Recorder(read_script(script), settings)
    recorder.record(recorder.script, [1], load)
    recorder.listen(new_listener)
    again = [s for s in recorder.script if recorder.verdicts(s)[1].problems]
    recorder.record(again, list(range(2, TAKES + 1)), load)
    recorder.listen(new_listener)
    doubtful = recorder.finish()
    write_report(doubtful, len(recorder.script))
    print(
        f"{len(recorder.script)} sentences ready. {len(again)} were recorded again, {len(doubtful)} are still doubtful."
    )
    print(f"Listen to them: {config.NARRATION / 'report.html'}")
