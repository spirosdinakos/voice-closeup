# What went wrong, and how we found it

None of these mistakes gave an error message. The loss looked fine in most of them. Each one was found by listening, and then by measuring what the ear had noticed.

## 1. Every sentence ended with 12 seconds of silence

**What we heard:** the voice finished its sentence and then stayed silent, for 10 to 12 seconds.

**The clue:** more training did not help. The pause was the same at step 550 and at step 800. A habit that fades should shrink. A fixed number points to the code.

**The cause:** the training code we started from filled every clip with silence up to 15 seconds. Our clips were 5.8 seconds on average. The voice had learned exactly what it was shown.

| Ten test sentences | Length | Longest pause |
| --- | --- | --- |
| Before training | 52 s | 1.8 s |
| Trained with the silence (step 800) | 140 s | 12.4 s |
| 250 steps after the fix (step 1050) | 44 s | under 1 s |

**What surprised us:** the loss *jumped* from 1.49 to 3.74 after the fix, and that was good news. Silence is easy to predict, and it had hidden the real score. Never compare losses from before and after a change in the data.

**In the code:** clips are never filled up, and every clip has a start sign and a stop sign (`VoiceLoss._wrap`).

## 2. The voice stopped in the middle of sentences

**The cause:** the clips followed the subtitle times, and subtitles break lines where the screen is full, not where a thought ends. Of 9,934 clips, only about 3,700 were real sentences.

**The fix:** a new cutter. It joins subtitles up to a sentence end, then looks for the real pause in the sound. Without a clear pause on both sides, the sentence is left out. A third of the clips gave a better voice, in a tenth of the time.

**In the code:** `cut.py`.

## 3. The check loss said one thing, the ear another

The lowest check loss was at step 750. The last save, at step 1176, was slightly worse on paper (3.46 against 3.44). In a one-minute test it made about 3 slips against 6, with better pauses.

**What we learned:** the loss is good for finding out *if* a training works. It is not good for choosing between two saves that are close. That is why `compare` exists.

## 4. The consonants were dull, and part of it was our fault

**What we heard:** σ and τ were not sharp enough.

**What we measured:** between 4 and 8 kHz, where the hiss of σ and the burst of τ live, the generated voice was 6.5 dB weaker than the real one. Training the sound part brought that down to 2.2 dB.

But the finished videos were still duller than the recordings. We suspected the video compression and measured every step. The compression changed almost nothing. The cause was a gentle noise cleaner that we had added ourselves: it took another 3 dB away.

**What we learned:** measure each step on its own before blaming one of them.

## 5. A target that was 0.02 seconds off

**The clue:** a warning that appeared in every step and looked harmless: "Reference mel length is not equal to 2 * reference token length".

**The cause:** the sound part expects two picture frames for each token. When a sample had an odd number of frames, everything after it moved by one frame. In a part of the examples, the model learned from a picture that was 0.02 seconds late.

**In the code:** `SoundLoss._reference` cuts both to the same moment, and `test_sample_and_tokens_end_together` keeps it that way.

## 6. The demo learned its sentences by heart

**What we saw:** the first demo trained on 37 clips, about three minutes of speech. The training loss fell beautifully, from 3.65 to 0.67. The check loss, on four sentences it was not learning from, went the other way.

| Demo with the same recordings | Learning rate | Rounds | Best check loss | Last check loss |
| --- | --- | --- | --- | --- |
| First try | 1e-4 | 10 | 4.29 | 5.33 |
| Second try | 2e-5 | 3 | 4.09 | 4.10 |

**What we heard:** the second one made fewer mistakes.

**What we learned:** with little speech, small steps and few rounds. A falling training loss alone proves nothing.

**In the code:** `trainer.chosen_save` takes the last save, but not if its check loss got clearly worse. Every training also prints its check loss before the first step.

## 7. The microphone was the limit

**What we heard:** blurred consonants in the demo, whatever we trained.

**What we measured:** the recordings had almost nothing above 8 kHz: a drop of about 30 dB within 1,000 Hz. Some microphones, many Bluetooth headsets among them, send only that much. A voice cannot learn a sound that is not in its recordings.

**In the code:** `read-aloud` lists the microphones and says so when one leaves out the high sounds.
