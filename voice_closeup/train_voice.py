"""Step 4. Learn how the person speaks: rhythm, pauses, emphasis.

The model reads the text and guesses the next speech token, again and again. The loss says how surprised it was by the
token that the person really used. Only a small LoRA addition learns. The original model stays frozen.
"""

import json
import random

import torch
import torch.nn.functional as F

from . import config, text
from . import model as chatterbox
from .lora import LoraSet
from .permission import need_permission
from .trainer import Trainer, split_clips

DROPOUT = 0.05
DROP_TEXT = 0.1  # share of clips learned without their text: speaking uses this for its "cfg weight"


class VoiceLoss:
    """Calculates how surprised the model is by the speech tokens of a clip."""

    def __init__(self, t3, condition, texts: dict[str, torch.Tensor], tokens: dict[str, torch.Tensor]) -> None:
        """Keep the model, the texts and the tokens ready."""
        self.t3, self.condition, self.texts, self.tokens = t3, condition, texts, tokens
        self.device = next(t3.parameters()).device

    def _wrap(self, start: int, middle: torch.Tensor, stop: int) -> torch.Tensor:
        """Start and stop signs matter: without the stop sign the voice never learns where a sentence ends."""
        return torch.cat([torch.tensor([start]), middle.long(), torch.tensor([stop])])[None].to(self.device)

    def __call__(self, clip: dict, rng: random.Random | None) -> torch.Tensor:
        """Show the model the text and the tokens so far, and compare each guess with the next real token."""
        t3, signs = self.t3, self.t3.hp
        written = self._wrap(signs.start_text_token, self.texts[clip["id"]], signs.stop_text_token)
        spoken = self._wrap(signs.start_speech_token, self.tokens[clip["id"]], signs.stop_speech_token)
        # The model sees everything except the last token, and must guess everything except the first.
        inputs = spoken[:, :-1]
        if rng is not None and rng.random() < DROP_TEXT:
            # With a cfg weight, Chatterbox builds two versions and blanks the text of the second. Keep that one.
            embeds, skip = t3.prepare_input_embeds(
                t3_cond=self.condition,
                text_tokens=written.repeat(2, 1),
                speech_tokens=inputs.repeat(2, 1),
                cfg_weight=0.5,
            )
            embeds = embeds[1:]
        else:
            embeds, skip = t3.prepare_input_embeds(
                t3_cond=self.condition, text_tokens=written, speech_tokens=inputs, cfg_weight=0.0
            )
        half = self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.float16 if half else torch.bfloat16, enabled=half):
            hidden = t3.tfmr(inputs_embeds=embeds, use_cache=False)[0][:, skip + written.size(1) :]
        return F.cross_entropy(t3.speech_head(hidden.float()).float()[0], spoken[0, 1:])


def main(resume: bool = False, stop_after: int = 0, load=chatterbox.load) -> None:
    """Load the model, add LoRA to the voice part and train it."""
    need_permission()
    settings = config.load_settings()
    if any(config.VOICE_SAVES.glob("step*.pt")) and not resume:
        raise SystemExit(f"There are saves already. Add --continue, or rename {config.VOICE_SAVES}")
    train, check = split_clips(json.loads(config.TRAIN_LIST.read_text(encoding="utf-8")))

    model = load()
    tokens = chatterbox.speech_tokens(model.s3gen.tokenizer, train + check)
    texts = {}
    for clip in train + check:
        ready = text.prepare(clip["text"], settings.language)
        texts[clip["id"]] = model.tokenizer.text_to_tokens(ready, language_id=settings.language).reshape(-1).cpu()
    t3, condition = model.t3, model.conds.t3
    del model  # the sound part is not needed here, and a small card needs the space
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for parameter in t3.parameters():
        parameter.requires_grad_(False)
    layers = LoraSet(t3.tfmr, chatterbox.VOICE_LAYERS, settings.voice.rank, settings.voice.alpha, DROPOUT)
    precision = torch.float16 if torch.cuda.is_available() else None
    loss = VoiceLoss(t3, condition, texts, tokens)
    trainer = Trainer("Voice training", config.VOICE_SAVES, layers, loss, settings.voice, precision)
    if resume:
        trainer.resume()
    trainer.run(train, check, stop_after)
