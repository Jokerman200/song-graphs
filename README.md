# Song Graphs

Drop a song on a window and get a video of it as maths: every part (voice, chords, bass, drums) is drawn as its own equation, played on its own, then all together. Everything runs on your PC.

![A frame from a video made by Song Graphs](docs/screenshot.png)

The screenshot is from a short tune written for this readme.

## What you need

- Windows 10 or 11, with Microsoft Edge (the app window)
- Python 3.12: `winget install Python.Python.3.12`
- ffmpeg on your PATH: `winget install Gyan.FFmpeg`
- For MP3s and other recordings: about 2 GB of disk and ideally 16 GB of memory

Node isn't needed.

## Install

In PowerShell, in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

This makes a `runtime` folder here and installs everything into it. Options: `-MidiOnly` (small, MIDI files only), `-Card` (use an NVIDIA graphics card to split songs; about 3 GB more), `-Python <path to python.exe>` if `py -3.12` doesn't find yours.

## Run

Double-click `run.cmd`, then drop a MIDI or a song on the window. Videos are saved in `Videos\Song Graphs`.

The first recording you open downloads the Demucs splitting model (about 80 MB). After that it works offline.

## What it can make

- A vertical Short: each part briefly, then all together. Optional "Guess the song" version.
- Long widescreen videos from a recording: how it was made, the song as a level, a 0% to 100% rebuild, or a ranking of 2 to 8 songs.
- Your own video can play behind the picture while everything plays together.

## Known limits

- Windows only.
- A MIDI file gives exact notes. A recording is worked out by listening, so some notes will be wrong.
- Long videos need a recording, not a MIDI.
- Rendering uses the processor and can take several minutes.
- Text uses the Windows fonts Cambria and Segoe UI.
- Optional joke captions in long videos need [llama.cpp](https://github.com/ggml-org/llama.cpp) in `llama\` and `Qwen3-8B-Q4_K_M.gguf` in `models\`. Without them, built-in lines are used. With them, the app looks the song's name up on Wikipedia; that is the only thing it sends anywhere.
- The code has a narrator option that the window doesn't offer. It isn't set up or included.

## Where things are

| File in `app` | What it does |
|---|---|
| `app.py`, `window.html` | the window and its little local server |
| `listen.py`, `split.py`, `follow_pitch.py` | splitting a recording and writing down its notes |
| `arrange.py`, `rebuild.py`, `real.py`, `sound.py` | turning notes into parts and sound |
| `engine.py`, `backdrop.py` | drawing the Short |
| `longform.py`, `formats.py`, `jokes.py`, `variety.py` | the long videos, and keeping videos different from each other |
| `power.py` | staying out of the way of other programs |

## Credits and licences

This code is MIT (see `LICENSE`). Nothing below is included here; `setup.ps1` downloads it, and each keeps its own licence. All instrument sounds are calculated by the code: there are no samples.

| What | Licence |
|---|---|
| NumPy, SciPy | BSD-3-Clause |
| OpenCV (headless) | Apache-2.0 |
| Matplotlib | Matplotlib licence (BSD style) |
| Pillow | MIT-CMU |
| python-soundfile (with libsndfile, LGPL) | BSD-3-Clause |
| mido | MIT |
| PyTorch, torchaudio | BSD style |
| [Demucs](https://github.com/facebookresearch/demucs) code | MIT |
| HTDemucs model weights | trained on research datasets (MUSDB18-HQ and Meta's own); check their terms before commercial use |
| [Basic Pitch](https://github.com/spotify/basic-pitch) and its model | Apache-2.0 |
| ONNX Runtime | MIT |
| lameenc (installed with Demucs) | LGPL-3.0 |
| tqdm | MPL-2.0 and MIT |
| ffmpeg (you install it) | LGPL or GPL, depending on the build |
| llama.cpp, Qwen3 (optional) | MIT, Apache-2.0 |

Only post videos of songs you made or have permission to use.
