"""LoRA and both trainings, with tiny stand-in models."""

import copy
import json

import numpy as np
import pytest
import soundfile as sf
import torch
from fakes import fake_model
from torch import nn

from voice_closeup import config, lora, train_sound, train_voice, trainer
from voice_closeup.config import TrainSettings


@pytest.fixture
def clips(work, monkeypatch):
    rows = []
    for i in range(14):
        seconds = 2.0 + (i % 4) * 1.2
        t = np.arange(int(seconds * 24_000)) / 24_000
        sf.write(config.CLIPS / f"c{i}.wav", 0.1 * np.sin(2 * np.pi * (110 + i) * t) * (1.2 + np.sin(4 * t)), 24_000)
        rows.append({"id": f"c{i}", "text": f"clip number {i}", "seconds": seconds})
    config.TRAIN_LIST.write_text(json.dumps(rows), encoding="utf-8")
    sf.write(config.SAMPLE, 0.1 * np.sin(np.arange(24_000 * 4) / 30), 24_000)
    quick = TrainSettings(rank=4, alpha=8, learning_rate=0.01, warmup_steps=2, epochs=4, accumulate=3, save_every=4)
    monkeypatch.setattr(config, "load_settings", lambda: config.Settings(voice=quick, sound=quick))


def test_lora_changes_nothing_before_training_and_merges_exactly(tmp_path):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(6, 6), nn.ReLU(), nn.Linear(6, 3))
    clean, x = copy.deepcopy(model), torch.randn(5, 6)
    layers = lora.LoraSet(model, ("0", "2"), rank=2, alpha=4)
    assert torch.equal(model(x), clean(x))
    assert not model[0].base.weight.requires_grad

    with torch.no_grad():
        for p in layers.parameters():
            p += torch.randn_like(p)
    torch.save({"step": 9, "config": {"rank": 2, "alpha": 4}, "lora_state_dict": layers.state()}, tmp_path / "s.pt")
    assert lora.merge(clean, tmp_path / "s.pt") == 9
    assert torch.allclose(model(x), clean(x), atol=1e-6)


def test_lora_says_so_when_no_layer_matches():
    with pytest.raises(ValueError, match="No layers"):
        lora.LoraSet(nn.Linear(2, 2), ("q_proj",), 2, 2)


@pytest.mark.parametrize("module, folder", [(train_voice, "VOICE_SAVES"), (train_sound, "SOUND_SAVES")])
def test_training_learns(clips, module, folder):
    module.main(load=fake_model)
    rows = trainer.read_log(getattr(config, folder))
    assert rows[-1]["check_loss"] < rows[0]["check_loss"]
    assert "best save" in (getattr(config, folder) / "live.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("module, folder", [(train_voice, "VOICE_SAVES"), (train_sound, "SOUND_SAVES")])
def test_stopping_and_continuing_gives_the_same_result(clips, work, module, folder):
    module.main(load=fake_model)
    saves = getattr(config, folder)
    straight = torch.load(trainer.list_saves(saves)[-1], weights_only=False)
    saves.rename(work / "straight")

    module.main(load=fake_model, stop_after=5)
    with pytest.raises(SystemExit):
        module.main(load=fake_model)  # never writes over a training by accident
    module.main(load=fake_model, resume=True)
    stopped = torch.load(trainer.list_saves(saves)[-1], weights_only=False)
    assert stopped["step"] == straight["step"]
    for name, value in straight["lora_state_dict"].items():
        assert torch.allclose(value, stopped["lora_state_dict"][name], atol=1e-6), name


def test_a_broken_save_is_skipped(clips):
    train_voice.main(load=fake_model, stop_after=8)
    trainer.list_saves(config.VOICE_SAVES)[-1].write_bytes(b"half a file")
    train_voice.main(load=fake_model, resume=True)
    assert trainer.step_of(trainer.list_saves(config.VOICE_SAVES)[-1]) == 16


def test_both_trainings_check_with_the_same_clips(clips):
    rows = json.loads(config.TRAIN_LIST.read_text(encoding="utf-8"))
    train, check = trainer.split_clips(rows)
    again = trainer.split_clips(rows[::-1])
    assert again == (train, check)
    assert not {c["id"] for c in train} & {c["id"] for c in check}


def test_sample_and_tokens_end_together(clips):
    """An odd number of picture frames once moved the training target by 0.02 s."""
    loss = train_sound.SoundLoss(fake_model().s3gen, np.ones(24_000, dtype=np.float32) * 0.1, {}, [])
    for samples in (24_000 * 5 + 481, 24_000 * 6 + 700, 24_000 * 12):
        found = loss._reference(np.ones(samples, dtype=np.float32) * 0.1)
        assert found["mel"].shape[2] == 2 * found["tokens"].shape[1]


def test_learning_rate_rises_then_falls():
    s = TrainSettings(rank=1, alpha=1, learning_rate=1.0, warmup_steps=10)
    rates = [trainer.learning_rate(i, 100, s) for i in range(100)]
    assert max(rates) == pytest.approx(1.0) and rates.index(max(rates)) in (9, 10)
    assert rates[0] == pytest.approx(0.1) and rates[-1] < 0.11


@pytest.mark.parametrize("last_loss, chosen", [(3.46, 40), (4.89, 20)])
def test_a_voice_that_learned_by_heart_is_not_chosen(work, last_loss, chosen):
    config.VOICE_SAVES.mkdir()
    rows = (
        "time,step,train_loss,check_loss,learning_rate\n10:00,20,3.6,3.44,1e-4\n10:01,40,1.8," + f"{last_loss},1e-4\n"
    )
    (config.VOICE_SAVES / "log.csv").write_text(rows, encoding="utf-8")
    for step in (20, 40):
        (config.VOICE_SAVES / f"step{step:05d}.pt").touch()
    assert trainer.step_of(trainer.chosen_save(config.VOICE_SAVES)) == chosen
