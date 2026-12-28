"""python -m voice_closeup <step>. Run it without a step to see the list."""

import argparse
import os
from pathlib import Path


def main() -> None:
    """Read the step from the command line and run it."""
    parser = argparse.ArgumentParser(prog="voice_closeup", description="From recordings to a checked narrator voice.")
    parser.add_argument("--folder", help="where recordings and results are kept (default: work)")
    steps = parser.add_subparsers(dest="step", required=True, metavar="step")

    steps.add_parser("record-yourself", help="0. record your own voice with one button")
    steps.add_parser("read-aloud", help="0. or read sentences from the screen: clips without subtitles or cutting")
    cut = steps.add_parser("cut", help="1. recordings and subtitles -> clips of whole sentences")
    cut.add_argument("--transcribe", action="store_true", help="write missing subtitles with Whisper")
    steps.add_parser("check", help="2. Whisper keeps only the clips that say what their text says")
    sample = steps.add_parser("sample", help="3. join the cleanest clips into one voice sample")
    sample.add_argument("--minutes", type=float, default=30)
    for name, text in (
        ("train-voice", "4. learn how the person speaks"),
        ("train-sound", "5. learn how the voice sounds"),
    ):
        train = steps.add_parser(name, help=text)
        train.add_argument("--continue", dest="resume", action="store_true", help="go on from the last save")
        train.add_argument("--stop-after", type=int, default=0, metavar="STEP", help="stop early, to try things out")
    steps.add_parser("compare", help="6. hear every version next to each other")
    record = steps.add_parser("record", help="7. record a whole script, check it, and repeat the bad takes")
    record.add_argument("script", type=Path, help=".txt with one sentence per line, or a Study Close-Up .json script")
    steps.add_parser("self-test", help="try every step for a few minutes, with the voice that Chatterbox brings along")
    steps.add_parser("say", help="write anything in a window and hear it in the trained voice")
    demo = steps.add_parser("demo", help="everything at once: read for five minutes, then hear your trained voice")
    demo.add_argument("--language", default="en", help="el and en have ready sentences")
    args = parser.parse_args()
    if args.folder:
        os.environ["VOICE_WORK"] = args.folder  # read by config, so it must be set before a step is loaded

    # Each step loads only what it needs, so "cut" works without a graphics card or PyTorch.
    match args.step:
        case "record-yourself":
            from .recorder import main as run

            run()
        case "read-aloud":
            from .read_aloud import main as run

            run()
        case "cut":
            from .cut import main as run

            run(args.transcribe)
        case "check":
            from .check import main as run

            run()
        case "sample":
            from .sample import main as run

            run(args.minutes)
        case "train-voice":
            from .train_voice import main as run

            run(args.resume, args.stop_after)
        case "train-sound":
            from .train_sound import main as run

            run(args.resume, args.stop_after)
        case "compare":
            from .compare import main as run

            run()
        case "say":
            from .say import main as run

            run()
        case "demo":
            os.environ.setdefault("VOICE_WORK", f"work-demo-{args.language}")
            from .demo import main as run

            run(args.language)
        case "self-test":
            os.environ["VOICE_WORK"] = "work-self-test"
            from .selftest import main as run

            run()
        case "record":
            from .record import main as run

            run(args.script)


if __name__ == "__main__":
    main()
