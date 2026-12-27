"""Tiny stand-ins with the same shape as Chatterbox. They train on a processor in seconds."""

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

SIGNS = SimpleNamespace(start_text_token=1, stop_text_token=2, start_speech_token=60, stop_speech_token=61)


class Block(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.q_proj, self.up_proj = nn.Linear(size, size), nn.Linear(size, size)

    def forward(self, x):
        past = torch.cumsum(self.q_proj(x), dim=1) / torch.arange(1, x.shape[1] + 1)[None, :, None]
        return x + torch.tanh(self.up_proj(past))


class Transformer(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Block(size), Block(size)])

    def forward(self, inputs_embeds, use_cache=False):
        for layer in self.layers:
            inputs_embeds = layer(inputs_embeds)
        return (inputs_embeds,)


class FakeT3(nn.Module):
    """Reads text, chooses speech tokens."""

    def __init__(self, size: int = 24) -> None:
        super().__init__()
        self.hp = SIGNS
        self.embed, self.tfmr, self.speech_head = nn.Embedding(64, size), Transformer(size), nn.Linear(size, 64)

    def prepare_input_embeds(self, t3_cond, text_tokens, speech_tokens, cfg_weight=0.0):
        written = self.embed(text_tokens)
        if cfg_weight > 0:
            written = torch.cat([written[:1], written[1:] * 0])
        start = t3_cond.expand(len(written), -1, -1)
        return torch.cat([start, written, self.embed(speech_tokens)], dim=1), start.shape[1]


class Estimator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q, self.out = nn.Linear(241, 64), nn.Linear(64, 80)

    def forward(self, x, mask, mu, t, spks, cond):
        time = t[:, None, None].expand(-1, -1, x.shape[2])
        return self.out(torch.tanh(self.to_q(torch.cat([x, mu, cond, time], 1).transpose(1, 2)))).transpose(1, 2)


class Encoder(nn.Module):
    def forward(self, x, length):
        return x.repeat_interleave(2, dim=1), None


class FakeS3Gen(nn.Module):
    """Turns speech tokens into sound."""

    def __init__(self) -> None:
        super().__init__()
        self.flow = nn.Module()
        self.flow.input_embedding, self.flow.encoder = nn.Embedding(64, 16), Encoder()
        self.flow.encoder_proj, self.flow.spk_embed_affine_layer = nn.Linear(16, 80), nn.Linear(8, 80)
        self.flow.decoder = nn.Module()
        self.flow.decoder.estimator = Estimator()
        self.tokenizer = SimpleNamespace(forward=self._tokens)

    @staticmethod
    def _tokens(waves):
        return torch.arange(len(waves[0]) // 640)[None] % 50, None

    @staticmethod
    def mel_extractor(wave):
        frames = wave[:, : wave.shape[1] // 480 * 480].reshape(1, -1, 480)
        return frames.abs().mean(-1)[:, None].expand(-1, 80, -1) * torch.linspace(1, 9, 80)[None, :, None]

    def embed_ref(self, wave, rate, device):
        wave = torch.from_numpy(np.asarray(wave, dtype=np.float32))[None]
        tokens = torch.arange(wave.shape[1] // 960)[None] % 50
        return {
            "prompt_token": tokens,
            "prompt_feat": self.mel_extractor(wave).transpose(1, 2),
            "embedding": torch.ones(8),
        }


def fake_model():
    torch.manual_seed(0)
    return SimpleNamespace(
        t3=FakeT3(),
        s3gen=FakeS3Gen(),
        conds=SimpleNamespace(t3=torch.zeros(1, 3, 24)),
        tokenizer=SimpleNamespace(
            text_to_tokens=lambda t, language_id: torch.tensor([3 + ord(c) % 50 for c in t])[None]
        ),
        sr=24_000,
    )
