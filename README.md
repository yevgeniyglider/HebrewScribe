# HebrewScribe

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS-lightgrey.svg)](#get-it)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Microsoft Store](https://img.shields.io/badge/Microsoft%20Store-HebrewScribe-0078D4)](https://apps.microsoft.com/detail/9PBS32VWZPBB)

A free, offline desktop application for transcription of Hebrew audio using
local Whisper models.

[Project Website](https://yevgeniyglider.com/hebrewscribe/) ·
[בעברית](https://yevgeniyglider.com/he/hebrewscribe/)

HebrewScribe turns Hebrew audio and video files into text on your own computer,
with no cloud services, no accounts, and no data leaving your machine. Queue a
handful of recordings or an entire folder, and let it run. Powered by
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) and a Whisper model
fine-tuned for Hebrew by [ivrit.ai](https://huggingface.co/ivrit-ai).

## Get it

**Windows** — install from the Microsoft Store. Installs the current version
and keeps it updated automatically:

<a href="https://apps.microsoft.com/detail/9PBS32VWZPBB">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://get.microsoft.com/images/en-us%20light.svg">
    <img src="https://get.microsoft.com/images/en-us%20dark.svg" width="200" alt="Get HebrewScribe from the Microsoft Store">
  </picture>
</a>

**macOS** — install from source, below.

A direct Windows installer (an older build, kept for PCs where the Microsoft
Store is unavailable or blocked by policy) is listed at
[yevgeniyglider.com/hebrewscribe](https://yevgeniyglider.com/hebrewscribe/).

![HebrewScribe main window](screenshot.png)

## Why HebrewScribe?

- **Hebrew-first:** For Hebrew it uses
  [ivrit-ai turbo v3](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2)
  — ivrit.ai's Hebrew fine-tune of Whisper large-v3-turbo, recommended by
  ivrit.ai for its speed — and downloads it on first use. English, Russian,
  French and other languages are also selectable
- **Private and open source:** All processing happens locally. No cloud, no
  telemetry, no accounts. The only network calls are model downloads -
  the transcription model the first time you use a language
- **Batch-oriented:** Queue files and folders, get per-file and batch ETAs with
  real-time progress
- **Speaker identification:** With speaker identification turned on, each line
  of the transcript is labelled by speaker
- **Nothing to configure:** The settings are written as plain sentences rather
  than a list of technical options. Click an underlined phrase to see the
  alternatives, described in plain words, with a recommended choice marked
  where there is one
- **Free:** No subscriptions, no usage limits, no expiry

Also included:

- 21 audio and video formats (MP3, WAV, M4A, MP4, MOV and more — audio is
  extracted from video automatically)
- Voice activity detection, which skips silence for faster processing
- Sleep prevention, to keep the machine awake through a long batch
- Live recording (experimental): dictate into the microphone and watch the
  transcript appear

## What you get

Each file can be saved in any combination of three formats:

- **`.txt`** — the plain transcript
- **`.srt`** — subtitles with timings
- **`.json`** — the full result with per-segment timestamps and, when speaker
  identification ran, the speaker id and display label on every segment

## System requirements

- **Microsoft Store app:** Windows 10 version 1809 or later, or Windows 11
- **From source:** Python 3.10+ and [FFmpeg](https://ffmpeg.org), on Windows or
  macOS

## Installation from source

```bash
pip install -e ".[faster]"
```

Run with `python -m hebrewscribe`, or double-click `HebrewScribe.pyw`
(Windows) / `HebrewScribe.command` (macOS).

### Speaker identification

Add the `diarization` extra. It pulls PyTorch, so prefer the CPU wheel index
unless you have a CUDA GPU:

```bash
pip install -e ".[faster,diarization]" --extra-index-url https://download.pytorch.org/whl/cpu
```

The speaker model (~33 MB) downloads automatically on first use and runs fully
offline afterwards. On macOS this needs Apple Silicon, because PyTorch no
longer publishes macOS wheels for Intel.

### Live recording

For dictation from the microphone, add the `recording` extra:

```bash
pip install -e ".[faster,recording]"
```

### Transcribing from the terminal

`hebrewscribe transcribe` runs a batch without opening a window:

```bash
hebrewscribe transcribe lecture.mp3 interview.mp4 -l he -o transcripts
```

Transcripts land beside the first file unless `-o` names a folder.
`hebrewscribe transcribe --help` lists the options: language, model, output
formats, speaker identification, and overwriting. With no arguments,
`hebrewscribe` opens the application window.

### Running on a GPU

Transcription runs on CTranslate2 through faster-whisper, which brings its own
CUDA support. The processing device is chosen in **Settings → Engine and
device**, and the choice matters:

- **Automatic** asks PyTorch whether a CUDA device is present. A plain
  `pip install ".[faster]"` has no PyTorch at all, so Automatic resolves to the
  CPU even on a machine with an NVIDIA card.
- **cuda** goes straight to faster-whisper and skips that check. This is the
  setting to use, and it needs the NVIDIA libraries CTranslate2 expects — see
  [faster-whisper's GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu).

Installing a CUDA build of PyTorch also makes Automatic resolve correctly, if
you would rather leave the setting alone.

## Models and downloads

The model for a language is downloaded the first time you transcribe in it.
After that, transcription needs no internet connection.

| Language | Model | Download |
|---|---|---:|
| Hebrew | ivrit-ai turbo v3 | 1.6 GB |
| English | distil-large-v3 | 1.5 GB |
| All other languages | whisper large-v3 | 3.1 GB |

## Architecture

HebrewScribe is a Python desktop application using tkinter for the GUI:

- **GUI:** tkinter with a custom flat theme, DPI-aware on Windows
- **Transcription:**
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper), which is
  CTranslate2-based
- **Speaker identification (optional):**
  [pyannote.audio](https://github.com/pyannote/pyannote-audio) community-1
  pipeline, fully offline with self-hosted weights
- **Audio:** FFmpeg for format conversion
- **Models:** Curated selection from
  [ivrit.ai](https://huggingface.co/ivrit-ai) (Hebrew) and
  [Systran](https://huggingface.co/Systran) (multilingual), downloaded from
  Hugging Face Hub

HebrewScribe is layered. `hebrewscribe/core` is the transcription engine —
model management, batch transcription, speaker identification, output
writing, and the run lifecycle — with no GUI dependencies;
`hebrewscribe/ui` is the tkinter application built on it. The core is
exercised headless by the test suite, and `hebrewscribe transcribe` runs
batches straight from the terminal.

## Contributing

Bug reports and pull requests are welcome — see
[CONTRIBUTING.md](CONTRIBUTING.md). To report a security problem privately,
see [SECURITY.md](SECURITY.md).

## Acknowledgments

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) by SYSTRAN for
  fast CTranslate2-based Whisper inference
- [Whisper](https://github.com/openai/whisper) by OpenAI for the speech
  recognition models
- [ivrit.ai](https://huggingface.co/ivrit-ai) for Hebrew-tuned Whisper models
- [FFmpeg](https://ffmpeg.org) for audio format handling

## License

MIT License. See [LICENSE](LICENSE) for the full text, and
[THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md) for bundled dependency
licenses.

---

[yevgeniyglider.com/hebrewscribe](https://yevgeniyglider.com/hebrewscribe/) ·
[בעברית](https://yevgeniyglider.com/he/hebrewscribe/) · Built by
[Yevgeniy Glider](https://yevgeniyglider.com)
