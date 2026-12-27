"""Writes subtitles with faster-whisper, on this computer."""

import sys
from pathlib import Path

MODELS = {"fast": "small", "better": "medium", "best": "large-v3"}  # downloaded once: about 0.5, 1.5 and 3 GB


def _has_card() -> bool:
    """True if faster-whisper can use an NVIDIA card."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # a broken driver must not stop us: the processor still works
        return False


def transcribe(media: Path, language: str = "", quality: str = "better") -> list[tuple[float, float, str]]:
    """(start, end, text) for every line. Uses an NVIDIA graphics card if it can, otherwise the processor."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("Whisper is not installed. Run: pip install faster-whisper")

    def listen(device: str, compute_type: str) -> list[tuple[float, float, str]]:
        """Transcribe the whole file on one device."""
        model = WhisperModel(MODELS.get(quality, quality), device=device, compute_type=compute_type)
        segments, info = model.transcribe(str(media), language=language or None, vad_filter=True)
        print(f"Whisper is listening to {media.name} ({info.duration / 60:.0f} minutes)", flush=True)
        return [(round(s.start, 2), round(s.end, 2), s.text.strip()) for s in segments if s.text.strip()]

    if _has_card():
        try:
            return listen("cuda", "int8_float16")
        except Exception as error:
            print(f"The graphics card could not be used ({error}). Using the processor: slower, same text.")
    return listen("cpu", "int8")
