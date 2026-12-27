"""Every test gets its own work folder, so nothing real is ever touched."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_closeup import config  # noqa: E402

FILES = [n for n in dir(config) if n.isupper() and isinstance(getattr(config, n), Path) and n != "WORK"]


@pytest.fixture
def work(tmp_path, monkeypatch):
    old = config.WORK
    for name in FILES:
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).relative_to(old))
    monkeypatch.setattr(config, "WORK", tmp_path)
    (tmp_path / "permission.txt").write_text("Speaker: test tone\n", encoding="utf-8")
    config.CLIPS.mkdir()
    return tmp_path
