"""LoRA: a small trainable addition next to a frozen layer.

A layer computes W·x. With LoRA it computes W·x + B·A·x·(alpha / rank). W never changes. A and B are thin matrices,
so the part that learns is a few percent of the model. B starts at zero: before training, nothing has changed.
"""

import math
from pathlib import Path

import torch
from torch import nn


class LoraLinear(nn.Module):
    """One frozen layer with its small trainable addition."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float = 0.0) -> None:
        """A gets small random numbers and B gets zeros, so the addition starts as exactly nothing."""
        super().__init__()
        device = base.weight.device
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=device) / math.sqrt(rank))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """The old answer plus the learned correction."""
        return self.base(x) + (self.dropout(x) @ self.A.T @ self.B.T) * self.scale


class LoraSet:
    """All the LoRA layers of one model part, which can be saved, loaded and trained together."""

    def __init__(self, root: nn.Module, targets: tuple[str, ...], rank: int, alpha: int, dropout: float = 0.0) -> None:
        """Freeze the model, then replace every target layer by a LoraLinear that contains it."""
        self.rank, self.alpha = rank, alpha
        self.layers: dict[str, LoraLinear] = {}
        names = [n for n, m in root.named_modules() if isinstance(m, nn.Linear) and _is_target(n, targets)]
        if not names:
            raise ValueError(f"No layers named {targets} in this model")
        for parameter in root.parameters():
            parameter.requires_grad_(False)
        for name in names:
            parent_name, _, child = name.rpartition(".")
            parent = root.get_submodule(parent_name)
            layer = LoraLinear(getattr(parent, child), rank, alpha, dropout)
            setattr(parent, child, layer)
            self.layers[name] = layer

    def parameters(self) -> list[nn.Parameter]:
        """The only numbers that the optimizer may change."""
        return [p for layer in self.layers.values() for p in (layer.A, layer.B)]

    def set_training(self, on: bool) -> None:
        """Dropout is for learning only. It must be off when we measure."""
        for layer in self.layers.values():
            layer.dropout.train(on)

    def state(self) -> dict[str, torch.Tensor]:
        """A copy of all A and B matrices, ready to be saved."""
        out = {}
        for name, layer in self.layers.items():
            out[f"{name}.lora_A"] = layer.A.detach().cpu().clone()
            out[f"{name}.lora_B"] = layer.B.detach().cpu().clone()
        return out

    def load(self, state: dict[str, torch.Tensor]) -> None:
        """Put a saved state back into the layers."""
        with torch.no_grad():
            for name, layer in self.layers.items():
                layer.A.copy_(state[f"{name}.lora_A"])
                layer.B.copy_(state[f"{name}.lora_B"])


def _is_target(name: str, targets: tuple[str, ...]) -> bool:
    """True if a layer name ends with one of the target names."""
    return any(name == t or name.endswith("." + t) for t in targets)


def merge(root: nn.Module, save: Path, strength: float = 1.0) -> int:
    """Add a trained save to the model's own weights, for speaking. Returns the training step of the save."""
    data = torch.load(save, map_location="cpu", weights_only=False)
    state = data["lora_state_dict"]
    scale = data["config"]["alpha"] / data["config"]["rank"] * strength
    with torch.no_grad():
        for name in (k.removesuffix(".lora_A") for k in state if k.endswith(".lora_A")):
            weight = root.get_submodule(name).weight
            weight += (state[f"{name}.lora_B"].float() @ state[f"{name}.lora_A"].float()).to(weight) * scale
    return data["step"]
