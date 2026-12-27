"""Loading Chatterbox, with the trained voice and the trained sound added."""

import sys
from pathlib import Path

import numpy as np
import torch

from . import config
from .lora import merge

# Where the two trainings happen. T3 reads text and chooses speech tokens. S3Gen turns the tokens into sound.
VOICE_LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SOUND_LAYERS = ("to_q", "to_k", "to_v", "to_out.0", "net.0.proj", "net.2")


def device() -> str:
    """The graphics card if there is one, otherwise the processor."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def voice_part(model) -> torch.nn.Module:
    """The transformer that chooses the speech tokens. The voice training changes only this."""
    return model.t3.tfmr


def sound_part(model) -> torch.nn.Module:
    """The network that removes noise until a sound picture is left. The sound training changes only this."""
    return model.s3gen.flow.decoder.estimator


def load(voice: Path | None = None, sound: Path | None = None):
    """Chatterbox Multilingual that speaks like the voice sample. `voice` and `sound` are training saves."""
    import perth

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        sys.exit('The watermark library did not load, and it stays on here. Try: pip install "setuptools<81"')
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    if not config.SAMPLE.exists():
        sys.exit("No voice sample yet. Run the sample step first.")
    model = ChatterboxMultilingualTTS.from_pretrained(device=device())
    if voice:
        merge(voice_part(model), voice)
    if sound:
        merge(sound_part(model), sound)
    model.prepare_conditionals(str(config.SAMPLE), exaggeration=config.load_settings().exaggeration)
    return model


def speak(model, text: str, seed: int, settings: config.Settings) -> np.ndarray:
    """Say one text. The same seed, text and settings give the same recording again."""
    torch.manual_seed(seed)
    wave = model.generate(
        text,
        language_id=settings.language,
        exaggeration=settings.exaggeration,
        cfg_weight=settings.cfg_weight,
        temperature=settings.temperature,
    )
    return wave.squeeze().cpu().numpy()


def speech_tokens(tokenizer, clips: list[dict]) -> dict[str, torch.Tensor]:
    """Every clip as speech tokens, 25 a second. Calculated once and kept on disk."""
    import librosa

    from . import audio

    tokens = torch.load(config.TOKENS) if config.TOKENS.exists() else {}
    todo = [c for c in clips if c["id"] not in tokens]
    for i, clip in enumerate(todo, 1):
        wave = librosa.resample(audio.read(config.CLIPS / f"{clip['id']}.wav"), orig_sr=24_000, target_sr=16_000)
        with torch.no_grad():
            found, _ = tokenizer.forward([librosa.util.normalize(wave)])
        tokens[clip["id"]] = torch.as_tensor(found).reshape(-1).short().cpu()
        if i % 200 == 0 or i == len(todo):
            print(f"  tokens: {i} of {len(todo)}", flush=True)
            torch.save(tokens, config.TOKENS)
    return tokens
