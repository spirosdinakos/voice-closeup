"""Reads subtitles (.vtt, .srt, or .json as [[start, end, text], ...]) into a list of (start, end, text)."""

import html
import json
import re
from pathlib import Path

T = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"


def _sec(g):
    """Hours, minutes, seconds and thousandths to seconds."""
    return int(g[0] or 0) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3].ljust(3, "0")) / 1000


def read(path: Path) -> list[tuple[float, float, str]]:
    """Read a subtitle file. Lines without text or time are skipped."""
    s = Path(path).read_text(encoding="utf-8-sig")
    if str(path).lower().endswith(".json"):
        return [(float(a), float(b), " ".join(str(t).split())) for a, b, t in json.loads(s) if str(t).strip()]
    cues = []
    for block in re.split(r"\n\s*\n", s.replace("\r\n", "\n")):
        m = re.search(T + r"\s*-->\s*" + T + r"[^\n]*\n?(.*)", block, re.S)
        if not m:
            continue
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", "", m[9])).split())
        if not text:
            continue
        a, b = _sec(m.groups()[:4]), _sec(m.groups()[4:8])
        if cues and cues[-1][2] == text:
            cues[-1] = (cues[-1][0], b, text)  # repeated live captions
        else:
            cues.append((a, b, text))
    return cues


def find_for(media: Path) -> Path | None:
    """The subtitle file with the same name: talk.mp4 and talk.vtt, or talk.en.vtt."""
    media = Path(media)
    return next(
        (
            p
            for e in (".vtt", ".srt", ".json")
            for p in sorted(media.parent.iterdir())
            if p.suffix.lower() == e and (p.stem == media.stem or p.stem.startswith(media.stem + "."))
        ),
        None,
    )


def save_vtt(cues: list[tuple[float, float, str]], path: Path) -> None:
    """Write subtitles in the .vtt format."""

    def t(s):
        """Seconds as 00:00:00.000."""
        return f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:06.3f}"

    path.write_text("WEBVTT\n\n" + "\n".join(f"{t(a)} --> {t(b)}\n{x}\n" for a, b, x in cues), encoding="utf-8")
