"""A voice is personal data, so every step that handles one asks first."""

import sys

from . import config


def need_permission() -> None:
    """Ask once whose voice this is and whether that person agreed. Stop without a clear yes."""
    if config.PERMISSION.exists():
        return
    print("\nWhose voice is this? Use your own, or the voice of someone who said yes to an AI copy of it.")
    speaker = input("Name of the speaker: ").strip()
    agreed = input("Is it your voice, or did this person agree? Type yes: ").strip().lower()
    if not speaker or agreed != "yes":
        sys.exit("Stopped. Ask the speaker first.")
    config.WORK.mkdir(parents=True, exist_ok=True)
    config.PERMISSION.write_text(
        f"Speaker: {speaker}\nThe user confirmed that the speaker agreed to an AI copy of this voice.\n",
        encoding="utf-8",
    )
