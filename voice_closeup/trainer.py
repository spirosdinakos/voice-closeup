"""The training loop that both trainings share: saves, exact continuing, held-back check, log and live page."""

import csv
import json
import math
import random
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import torch

from . import config
from .config import TrainSettings
from .live import write_page
from .lora import LoraSet

# loss(clip, rng) -> a loss to learn from. With rng=None: the same calculation every time, for the check.
LossFunction = Callable[[dict, random.Random | None], torch.Tensor]


def split_clips(clips: list[dict]) -> tuple[list[dict], list[dict]]:
    """Clips to learn from and clips to check with. Decided once, then kept, so both trainings use the same ones."""
    if config.SPLIT.exists():
        data = json.loads(config.SPLIT.read_text(encoding="utf-8"))
        return data["train"], data["check"]
    clips = list(clips)
    random.Random(7).shuffle(clips)
    count = max(2, min(4, len(clips) // 10), min(80, len(clips) // 25))
    data = {"check": clips[:count], "train": clips[count:]}
    config.SPLIT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data["train"], data["check"]


def learning_rate(step: int, total: int, settings: TrainSettings) -> float:
    """Rise during the warm-up, then follow a cosine down to a tenth."""
    if step < settings.warmup_steps:
        return settings.learning_rate * (step + 1) / settings.warmup_steps
    progress = (step - settings.warmup_steps) / max(1, total - settings.warmup_steps)
    return settings.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, progress))))


def list_saves(folder: Path) -> list[Path]:
    """All saves in a folder, oldest first."""
    return sorted(folder.glob("step*.pt"))


def step_of(save: Path) -> int:
    """The training step in the name of a save."""
    return int(save.stem.removeprefix("step"))


def read_log(folder: Path) -> list[dict]:
    """The losses of every save, as numbers."""
    file = folder / "log.csv"
    if not file.exists():
        return []
    with open(file, encoding="utf-8", newline="") as handle:
        return [{k: float(v) for k, v in row.items() if k != "time"} for row in csv.DictReader(handle)]


def best_save(folder: Path) -> Path | None:
    """The save with the lowest check loss."""
    saves = {step_of(s): s for s in list_saves(folder)}
    rows = [r for r in read_log(folder) if r["step"] in saves]
    return saves[int(min(rows, key=lambda r: r["check_loss"])["step"])] if rows else None


def chosen_save(folder: Path) -> Path | None:
    """The save to speak with: the last one, unless it got clearly worse on sentences it never saw.

    With hours of speech the last save sounded better than the best one, although its check loss was a little higher.
    With minutes of speech the last save has learned the sentences by heart, and the check loss shows it.
    """
    saves, best = list_saves(folder), best_save(folder)
    if not best:
        return saves[-1] if saves else None
    losses = {int(row["step"]): row["check_loss"] for row in read_log(folder)}
    by_heart = losses.get(step_of(saves[-1]), 0) > losses[step_of(best)] + 0.1
    return best if by_heart else saves[-1]


class Trainer:
    """Trains one LoraSet with one loss function. It does not know which part of the voice it trains."""

    def __init__(
        self,
        name: str,
        folder: Path,
        layers: LoraSet,
        loss: LossFunction,
        settings: TrainSettings,
        precision: torch.dtype | None = None,
    ) -> None:
        """`precision` is the number format. With float16, the scaler keeps tiny gradients from becoming zero."""
        self.name, self.folder, self.layers, self.loss, self.settings = name, folder, layers, loss, settings
        self.optimizer = torch.optim.AdamW(
            layers.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
        self.step = 0

    def resume(self) -> None:
        """Load the newest save that can be read."""
        for save in reversed(list_saves(self.folder)):
            try:
                data = torch.load(save, map_location="cpu", weights_only=True)
            except Exception as error:  # a damaged file can fail in many ways, and each one means: try the one before
                print(f"Cannot read {save.name}: {error}")
                continue
            self.layers.load(data["lora_state_dict"])
            self.step = data["step"]
            state_file = self.folder / "state.pt"
            if state_file.exists():
                state = torch.load(state_file, map_location="cpu", weights_only=True)
                if state["step"] == self.step:
                    self.optimizer.load_state_dict(state["optimizer"])
                    self.scaler.load_state_dict(state["scaler"])
            print(f"Going on from step {self.step}")
            return

    def check(self, clips: list[dict]) -> float:
        """The average loss on the held-back clips. Nothing is learned here."""
        self.layers.set_training(False)
        with torch.no_grad():
            result = sum(self.loss(c, None).item() for c in clips) / len(clips)
        self.layers.set_training(True)
        return result

    def save(self, train_loss: float, check_loss: float, total: int) -> None:
        """Write the save, the state for continuing, one line in the log, and the live page."""
        lora = {"rank": self.layers.rank, "alpha": self.layers.alpha}
        _write(
            self.folder / f"step{self.step:05d}.pt",
            {"step": self.step, "check_loss": check_loss, "config": lora, "lora_state_dict": self.layers.state()},
        )
        _write(
            self.folder / "state.pt",
            {"step": self.step, "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict()},
        )
        file = self.folder / "log.csv"
        is_new = not file.exists()
        with open(file, "a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if is_new:
                writer.writerow(["time", "step", "train_loss", "check_loss", "learning_rate"])
            rate = self.optimizer.param_groups[0]["lr"]
            writer.writerow(
                [f"{datetime.now():%H:%M}", self.step, f"{train_loss:.4f}", f"{check_loss:.4f}", f"{rate:.2e}"]
            )
        write_page(self.folder / "live.html", self.name, read_log(self.folder), total)
        print(f"SAVED step {self.step} of {total}   training {train_loss:.3f}   check {check_loss:.3f}", flush=True)

    def run(self, train: list[dict], check: list[dict], stop_after: int = 0) -> None:
        """Train until the last step, the time limit, or `stop_after`. Every random choice depends only on the step,
        so a run that was stopped and continued ends with the same numbers as one that was not."""
        settings = self.settings
        self.folder.mkdir(parents=True, exist_ok=True)
        per_epoch = max(1, len(train) // settings.accumulate)
        total = per_epoch * settings.epochs
        started, first, losses, skipped = time.time(), self.step, [], 0
        self.layers.set_training(True)
        print(f"{self.name}: {len(train)} clips, {total} steps, a save every {settings.save_every}")

        if self.step == 0:
            # Without this number, nobody can say whether the training helped at all.
            print(f"Before training: check {self.check(check):.3f}", flush=True)

        while self.step < total:
            epoch, position = divmod(self.step, per_epoch)
            # A new order in every round, but always the same one for the same round.
            order = list(range(len(train)))
            random.Random(100 + epoch).shuffle(order)
            rng = random.Random(self.step)
            torch.manual_seed(self.step)
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate(self.step, total, settings)

            for i in order[position * settings.accumulate : (position + 1) * settings.accumulate]:
                try:
                    loss = self.loss(train[i], rng)
                    self.scaler.scale(loss / settings.accumulate).backward()
                    losses.append(loss.item())
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    skipped += 1
                    print(f"  not enough memory for {train[i]['id']}, skipped ({skipped})")
            # Limit the size of one correction, so a single strange clip cannot spoil the voice.
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.layers.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1

            hours = (time.time() - started) / 3600
            late = bool(settings.max_hours) and hours > settings.max_hours
            stop = late or (stop_after and self.step >= stop_after)
            if self.step % 10 == 0:
                left = hours / (self.step - first) * (total - self.step)
                print(f"step {self.step} of {total}, about {left:.1f} h left", flush=True)
            if self.step % settings.save_every == 0 or self.step == total or stop:
                self.save(sum(losses) / max(1, len(losses)), self.check(check), total)
                losses = []
            if stop:
                print("Stopped here. Continue with --continue.")
                return
        print("TRAINING FINISHED")


def _write(path: Path, data: dict) -> None:
    """Write to a temporary file first, so a power cut never leaves half a save."""
    temporary = path.with_name(path.name + ".part")
    torch.save(data, temporary)
    temporary.replace(path)
