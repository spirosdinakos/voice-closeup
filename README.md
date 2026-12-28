# Voice Close-Up

[![Tests](https://github.com/spirosdinakos/voice-closeup/actions/workflows/test.yml/badge.svg)](https://github.com/spirosdinakos/voice-closeup/actions/workflows/test.yml)

**From ordinary recordings to a checked narrator voice, on one 6 GB graphics card, without sending anything away.**

Training code for voices is easy to find. The hard parts are around it: cutting clean clips from hours of speech, knowing whether the training worked, and recording a long script without listening to every line. This project covers the whole way, on top of [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox).

```mermaid
flowchart LR
  R[Recordings<br>+ subtitles] --> C[cut<br>whole sentences] --> W[check<br>Whisper listens] --> S[sample<br>30 clean minutes]
  S --> V[train-voice<br>how they speak] --> X[train-sound<br>how they sound] --> L[compare<br>your ear decides] --> N[record<br>retakes by itself]
```

> **Only with permission.** Use your own voice, or the voice of someone who has said yes to an AI copy. Every step asks, and the watermark stays on. See the [rules](RULES.md).

## Try it with your own voice

You need Python 3.11, [FFmpeg](https://ffmpeg.org/download.html), a microphone and an NVIDIA card with 6 GB or more.

```bash
git clone https://github.com/spirosdinakos/voice-closeup
cd voice-closeup
# On Windows this line comes first, or everything runs on the processor
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[train,microphone]"
python -m voice_closeup demo             # --language el for Greek
```

1. A window shows 45 sentences, one at a time. Press Space, read, press Space again. That is about five minutes of speech.
2. Both trainings run by themselves.
3. A page plays three sentences that the training never heard: the real you, next to every version of the copy.

Then write anything, and hear it in your voice:

```bash
python -m voice_closeup --folder work-demo-en say
```

Use a wired microphone: many Bluetooth headsets leave out the high sounds, and the consonants get blurred. Five minutes are enough to hear the idea, not for a voice you would publish.

## What it reached

One Greek speaker, 17 recordings, one NVIDIA card with 6 GB:

| Step | Result |
| --- | --- |
| Cut | 3,660 clips that start and end in a real pause |
| Check | 3,216 kept (88%), 8.55 hours |
| Train the voice | 1,176 steps in 2 h 10 min. Check loss 4.25 → 3.44 |
| Train the sound | 2,352 steps in 3 h. Check loss 0.61 → 0.47 |
| Record a script | 1,844 passages for 4.7 hours of lessons. 370 looked doubtful after one take, 126 after the retakes |

![Check loss falls in both trainings](docs/images/losses.svg)

The second training is the less common one. Most LoRA projects we found for Chatterbox train the part that reads the text (T3). It decides rhythm and pauses, but not the colour of the voice. Training the part that makes the sound (S3Gen) brought the consonants closer to the real recordings:

![The sound training brings every group of consonants closer](docs/images/consonants.svg)

## Train a voice for real work

This needs an hour of clear speech or more. Put the recordings in `work/recordings`, with subtitles of the same name (`talk.mp4` and `talk.vtt`).

```bash
python -m voice_closeup self-test        # about 15 minutes: does every step work on this computer?
python -m voice_closeup cut              # add --transcribe to write missing subtitles
python -m voice_closeup check
python -m voice_closeup sample
python -m voice_closeup train-voice      # open work/voice_saves/live.html to watch
python -m voice_closeup train-sound
python -m voice_closeup compare          # listen before you trust any number
python -m voice_closeup record script.txt
```

Every step can be stopped and started again. Settings go in `work/settings.toml`:

```toml
language = "en"      # any language of Chatterbox Multilingual

[voice]
epochs = 3
learning_rate = 4e-5
```

## How it works

| Idea | Why |
| --- | --- |
| Clips are cut in the real pause, not at the subtitle time | Half words teach a voice to stop in the middle of a sentence |
| Whisper must hear the first and the last words of a clip | Wrong subtitles and other speakers drop out |
| LoRA, written in [80 lines](voice_closeup/lora.py) | The original model stays frozen, so 6 GB is enough |
| Speech tokens are calculated once and kept | The first version did this work again in every step. A step fell from 85 to 7 seconds, together with the next point |
| The sound part is taken off the card while the voice trains | It isn't needed there |
| Every random choice depends only on the step | A run that was stopped gives the same result as one that wasn't. A [test](tests/test_training.py) proves it |
| Takes are compared by sound, not by spelling | In Greek, "τη θέση" and "τι θέσει" sound the same |

[**What went wrong, and how we found it**](docs/what-went-wrong.md) is the most useful page here. It has seven mistakes that no error message showed.

## Honest limits

- Tested with one speaker, one language and one computer.
- Questions still sound weak. Only 123 of the training clips end with one.
- A trained sound can blur a letter now and then ("μ" heard as "ν"). That is why `record` makes retakes.
- The recordings, the clips and the trained voice are not here, and won't be.

The numbers above come from the working scripts, and this repository is their cleaned-up version. The demo has run from start to finish on the same 6 GB card. The [tests](tests) run on small stand-in models, because a free test server has no graphics card.

## Thanks

- [Chatterbox](https://github.com/resemble-ai/chatterbox) by Resemble AI, the model behind all this (MIT).
- [Ahmed Ezzat's LoRA project](https://github.com/Ahmed-Ezzat20/chatterbox-finetuning-multilingual), where we started. The LoRA settings for the voice (rank, alpha, layers) come from there. For live charts and merging in more languages, look there too.
- [Whisper](https://github.com/openai/whisper) by OpenAI, and the [LoRA paper](https://arxiv.org/abs/2106.09685).

Made for [Study Close-Up](https://github.com/spirosdinakos/study-closeup), which turns long lectures into short lessons. It works alone, too.

MIT licence. See [THIRD_PARTY.md](THIRD_PARTY.md).
