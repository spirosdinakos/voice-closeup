"""Step 2. Whisper listens to every clip. A clip stays only if it says what its text says.

Wrong subtitles, other speakers and cut words drop out here, before they can teach the voice anything.
"""

import json

from . import audio, config, text
from .permission import need_permission


def judge(written: str, heard: str) -> dict[str, float]:
    """How well the whole text, its first three words and its last three words match."""
    a, b = text.words(written), text.words(heard)
    if not a or not b:
        return {"all": 0.0, "first": 0.0, "last": 0.0}
    first, last = "".join(a[:3]), "".join(a[-3:])
    joined = "".join(b)
    return {
        "all": round(text.similarity("".join(a), joined), 3),
        "first": round(text.similarity(first, joined[: len(first)]), 3),
        "last": round(text.similarity(last, joined[-len(last) :]), 3),
    }


def is_good(score: dict[str, float]) -> bool:
    """The whole text must match well. The first and last words may match less, because Whisper often mishears them."""
    return score["all"] >= 0.84 and score["first"] >= 0.6 and score["last"] >= 0.6


def main(listener=None) -> None:
    """Check every new clip and write the list of clips to train with. Clips that were checked before are skipped."""
    need_permission()
    settings = config.load_settings()
    clips = json.loads(config.CLIP_LIST.read_text(encoding="utf-8"))
    done = {}
    if config.CHECKED.exists():
        for line in config.CHECKED.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            done[entry["id"]] = entry

    # Clips of similar length together: less empty space in each batch, so it is faster.
    todo = sorted((c for c in clips if c["id"] not in done), key=lambda c: c["seconds"])
    print(f"{len(clips)} clips, {len(todo)} to check")
    if todo:
        from .whisper import Listener

        listener = listener or Listener(settings.whisper_model, settings.language)
        with open(config.CHECKED, "a", encoding="utf-8") as log:
            for i in range(0, len(todo), 24):
                batch = todo[i : i + 24]
                heard = listener.hear([audio.read(config.CLIPS / f"{c['id']}.wav") for c in batch])
                for clip, said in zip(batch, heard):
                    done[clip["id"]] = clip | {"heard": said} | judge(clip["text"], said)
                    log.write(json.dumps(done[clip["id"]], ensure_ascii=False) + "\n")
                log.flush()
                print(f"  {min(i + 24, len(todo))} of {len(todo)}", flush=True)

    kept = [c for c in clips if is_good(done[c["id"]])]
    config.TRAIN_LIST.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    hours = sum(c["seconds"] for c in kept) / 3600
    questions = sum(c["text"].rstrip().endswith(("?", ";", "\u037e")) for c in kept)
    print(f"Kept {len(kept)} of {len(clips)} clips, {hours:.2f} hours. {questions} end with a question. Next: sample")
    # So few good clips mean that the subtitles don't fit the recording. Training on them would waste hours.
    if len(kept) < 0.5 * len(clips):
        raise SystemExit("Fewer than half passed. Check the subtitles before you train.")
