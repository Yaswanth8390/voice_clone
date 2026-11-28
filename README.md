# voice_clone

Scripts to build a single-narrator voice dataset from YouTube audio and train an RVC v2 voice model with [Applio](https://github.com/IAHispano/Applio).

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `collect.py <url or links.txt>` | Downloads audio-only WAVs into `raw/` (yt-dlp) |
| 2 | `clean.py [--ref ROBLOX.mpeg] [--threshold 0.75]` | Demucs removes music → Whisper splits into 3–10 s clips → Resemblyzer keeps only clips matching the reference narrator → `dataset/narrator/` + `dataset/metadata.csv` |
| 3 | `setup_applio.ps1` | One-time install of Applio (own Python env, CUDA torch, pretrained HiFi-GAN / ContentVec / RMVPE) into `applio/` |
| 4 | `train.ps1 [-Epochs 300] [-Batch 4] [-Name narrator] [-Fresh]` | Preprocess → RMVPE pitch + ContentVec features → train → build index; copies `.pth` + `.index` to `models/` |

Settings target an RTX 3050 Laptop (4 GB VRAM): batch 4 + gradient checkpointing, 40 kHz.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install yt-dlp librosa soundfile demucs openai-whisper webrtcvad-wheels
.\.venv\Scripts\python.exe -m pip install --no-deps resemblyzer
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Then run the steps above. Run the `.ps1` scripts with `powershell -ExecutionPolicy Bypass -File .\<script>.ps1`.

## Data

The audio (`raw/`, `sep/`, `dataset/`) is not stored in this repo. The cleaned dataset is hosted separately on Hugging Face Hub.

## Notes

- `setup_applio.ps1` calls the installer by full path because `NoDefaultCurrentDirectoryInExePath=1` blocks bare names in some shells.
- Make sure you have the right to use the voice before you train on it or monetize the results.
