"""Step 5. Learn how the voice sounds: its colour, and how sharp the consonants are.

The sound part of Chatterbox turns speech tokens into a picture of the sound (a mel spectrogram). It works by removing
noise. So for training, the real picture of a clip is covered with noise, a little or a lot, and the model must point
from the noisy picture to the real one (conditional flow matching). Again, only a small LoRA addition learns.
"""

import json
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from . import audio, config
from . import model as chatterbox
from .lora import LoraSet
from .permission import need_permission
from .trainer import Trainer, split_clips

SAMPLE_SECONDS = 10  # the sound part hears only this much of the voice sample
FRAME = 960  # samples per speech token: 0.04 s
DROP_HINTS = 0.2  # share of clips without tokens and sample, as in the original training
OTHER_SAMPLE = 0.5  # share of clips with another sample of the person, so it does not learn only one
CHECK_NOISE = (0.15, 0.4, 0.65, 0.9)
MAX_FRAMES = 1300  # 26 seconds of sample and clip together


class SoundLoss:
    """Calculates how far the model is from the real sound of a clip."""

    def __init__(self, s3gen, sample: np.ndarray, tokens: dict[str, torch.Tensor], others: list[dict]) -> None:
        """Keep the model, the tokens and the sample of the speaker ready."""
        self.s3gen, self.flow, self.tokens = s3gen, s3gen.flow, tokens
        self.others = [c for c in others if c["seconds"] >= 5]
        self.device = next(s3gen.flow.parameters()).device
        self.rms = float(np.sqrt((sample**2).mean()))
        self.sample = self._reference(sample)
        bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        self.precision = torch.bfloat16 if bf16 else None

    def _reference(self, wave: np.ndarray) -> dict[str, torch.Tensor]:
        """What the model is told about the speaker: tokens, picture and voice print of a few seconds."""
        wave = wave[: SAMPLE_SECONDS * config.SAMPLE_RATE]
        wave = audio.match_level(wave[: len(wave) // FRAME * FRAME], self.rms)
        with torch.no_grad():
            found = self.s3gen.embed_ref(wave, config.SAMPLE_RATE, device=self.device)
        # Tokens and picture must stop at the same moment. One frame too many shifts everything after it.
        count = min(found["prompt_token"].shape[1], found["prompt_feat"].shape[1] // 2)
        return {
            "tokens": found["prompt_token"][:, :count].clone(),
            "mel": found["prompt_feat"][:, : 2 * count].transpose(1, 2).clone(),
            "speaker": torch.atleast_2d(found["embedding"]).clone(),
        }

    def _clip(self, clip: dict) -> np.ndarray:
        """The sound of one clip."""
        return audio.read(config.CLIPS / f"{clip['id']}.wav")

    def __call__(self, clip: dict, rng: random.Random | None) -> torch.Tensor:
        """Learning uses one random noise level. The check always uses the same four, so checks can be compared."""
        if rng is None:
            seed = sum(clip["id"].encode())
            losses = [self._at(clip, self.sample, level, seed + i) for i, level in enumerate(CHECK_NOISE)]
            return torch.stack(losses).mean()
        reference = self.sample
        if self.others and rng.random() < OTHER_SAMPLE:
            other = rng.choice(self.others)
            if other["id"] != clip["id"]:
                reference = self._reference(self._clip(other))
        return self._at(clip, reference, rng.random(), rng.getrandbits(40), hints=rng.random() >= DROP_HINTS)

    def _at(self, clip: dict, reference: dict, level: float, seed: int, hints: bool = True) -> torch.Tensor:
        """The loss at one noise level: 0 is all noise, 1 is the real picture."""
        flow, given = self.flow, reference["mel"].shape[2]
        wave = audio.match_level(self._clip(clip), self.rms).astype(np.float32)
        with torch.no_grad():
            mel = self.s3gen.mel_extractor(torch.from_numpy(wave)[None].to(self.device))
            tokens = self.tokens[clip["id"]].long().to(self.device)[None]
            count = min(tokens.shape[1], mel.shape[2] // 2, (MAX_FRAMES - given) // 2)
            all_tokens = torch.cat([reference["tokens"].long(), tokens[:, :count]], dim=1)
            real = torch.cat([reference["mel"], mel[:, :, : 2 * count]], dim=2)

            speaker = flow.spk_embed_affine_layer(F.normalize(reference["speaker"], dim=1))
            length = torch.tensor([all_tokens.shape[1]], device=self.device)
            encoded, _ = flow.encoder(flow.input_embedding(all_tokens), length)
            content = flow.encoder_proj(encoded).transpose(1, 2)
            frames = min(content.shape[2], real.shape[2])
            content, real = content[:, :, :frames], real[:, :, :frames]
            known = torch.zeros_like(real)
            known[:, :, :given] = reference["mel"]
            if not hints:
                content, speaker, known = content * 0, speaker * 0, known * 0

            # The cosine gives more training to noisy pictures, as in the original training of Chatterbox.
            time = 1 - math.cos(level * math.pi / 2)
            noise = torch.randn(real.shape, generator=torch.Generator().manual_seed(seed)).to(self.device)
            noisy = (1 - time) * noise + time * real
            # This is what the model must guess: the straight way from the noise to the real picture.
            direction = real - noise

        with torch.autocast(self.device.type, dtype=self.precision or torch.bfloat16, enabled=bool(self.precision)):
            guess = flow.decoder.estimator(
                noisy,
                torch.ones(1, 1, frames, device=self.device),
                content,
                torch.tensor([time], device=self.device, dtype=real.dtype),
                speaker,
                known,
            )
        return F.mse_loss(guess.float()[:, :, given:], direction[:, :, given:])  # only the clip, not the sample


def main(resume: bool = False, stop_after: int = 0, load=chatterbox.load) -> None:
    """Load the model, add LoRA to the sound part and train it."""
    need_permission()
    settings = config.load_settings()
    if any(config.SOUND_SAVES.glob("step*.pt")) and not resume:
        raise SystemExit(f"There are saves already. Add --continue, or rename {config.SOUND_SAVES}")
    train, check = split_clips(json.loads(config.TRAIN_LIST.read_text(encoding="utf-8")))

    model = load()
    s3gen = model.s3gen
    del model.t3
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tokens = chatterbox.speech_tokens(s3gen.tokenizer, train + check)
    for parameter in s3gen.parameters():
        parameter.requires_grad_(False)
    s3gen.eval()
    layers = LoraSet(s3gen.flow.decoder.estimator, chatterbox.SOUND_LAYERS, settings.sound.rank, settings.sound.alpha)
    sample = audio.read(config.SAMPLE)[: SAMPLE_SECONDS * config.SAMPLE_RATE]
    loss = SoundLoss(s3gen, sample, tokens, train)
    trainer = Trainer("Sound training", config.SOUND_SAVES, layers, loss, settings.sound)
    if resume:
        trainer.resume()
    trainer.run(train, check, stop_after)
