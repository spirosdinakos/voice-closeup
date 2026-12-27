# Third-party software

Nothing from other projects is copied into this repository. These are used, and each has its own licence:

| Project | Used for | Licence |
| --- | --- | --- |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) (Resemble AI) | The model and its code | MIT |
| [PyTorch](https://pytorch.org) | Training | BSD-3-Clause |
| [Transformers](https://github.com/huggingface/transformers) (Hugging Face) | Running Whisper | Apache-2.0 |
| [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) (OpenAI) | Listening to clips and takes | Apache-2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Writing subtitles, optional | MIT |
| [librosa](https://librosa.org), [soundfile](https://github.com/bastibe/python-soundfile), [NumPy](https://numpy.org) | Audio | ISC, BSD-3-Clause, BSD-3-Clause |
| [FFmpeg](https://ffmpeg.org) | Reading recordings | LGPL or GPL |

Ideas and settings: the LoRA rank, alpha and target layers of the voice training follow [chatterbox-finetuning-multilingual](https://github.com/Ahmed-Ezzat20/chatterbox-finetuning-multilingual) by Ahmed Ezzat (MIT). The loss of the sound training is the conditional flow matching loss of Chatterbox and [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0).
