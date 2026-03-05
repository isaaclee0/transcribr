# Transcribr

Upload audio (sermons, etc.) and get a transcript (`.txt`) and subtitles (`.srt`) using OpenAI Whisper.

## Setup

```bash
cd ~/Projects/transcribr
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires **ffmpeg** (e.g. `brew install ffmpeg`).

## Run

- **Development:** `flask run --host=0.0.0.0` (then open http://localhost:5000)
- **Production (homelab):** `gunicorn -w 1 -b 0.0.0.0:5000 app:app`

## CLI

```bash
python transcribe.py path/to/audio.mp3 --srt -m base
```
