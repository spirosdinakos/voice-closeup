"""Whisper on the graphics card: what is said in a clip?"""

import numpy as np

from .config import SAMPLE_RATE


class Listener:
    """Loads Whisper once and halves the batch when the card runs out of memory."""

    def __init__(self, model_name: str, language: str, batch: int = 6) -> None:
        """Load the model, in half precision on a graphics card."""
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.language, self.batch = language, batch
        self.processor = WhisperProcessor.from_pretrained(model_name)
        model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=self.dtype)
        self.model = model.to(self.device).eval()

    def _hear(self, waves: list[np.ndarray]) -> list[str]:
        """One batch of clips to texts. Whisper needs 16,000 samples a second."""
        import torch
        import torchaudio

        waves = [torchaudio.functional.resample(torch.from_numpy(w), SAMPLE_RATE, 16_000).numpy() for w in waves]
        features = self.processor(waves, sampling_rate=16_000, return_tensors="pt").input_features
        with torch.no_grad():
            tokens = self.model.generate(
                features.to(self.device, dtype=self.dtype),
                language=self.language,
                task="transcribe",
                num_beams=1,
                max_new_tokens=220,
            )
        return [t.strip() for t in self.processor.batch_decode(tokens, skip_special_tokens=True)]

    def hear(self, waves: list[np.ndarray]) -> list[str]:
        """All clips to texts, in the same order."""
        import torch

        texts: list[str] = []
        while len(texts) < len(waves):
            try:
                texts += self._hear(waves[len(texts) : len(texts) + self.batch])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.batch == 1:
                    raise
                self.batch //= 2
        return texts
