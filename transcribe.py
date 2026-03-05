#!/usr/bin/env python3
"""
Transcribe sermon (or any) audio files using OpenAI Whisper.
Usage:
  python transcribe.py path/to/audio.mp3
  python transcribe.py path/to/audio.mp3 --srt -m small
"""

import argparse
import sys
from pathlib import Path


def transcribe(
    audio_path: str,
    model_size: str = "base",
    output_txt: bool = True,
    output_srt: bool = False,
) -> str:
    """Transcribe audio file and optionally save to .txt and/or .srt."""
    try:
        import whisper
    except ImportError:
        print("Install whisper first: pip install openai-whisper", file=sys.stderr)
        print("You also need ffmpeg installed (e.g. brew install ffmpeg).", file=sys.stderr)
        sys.exit(1)

    path = Path(audio_path).resolve()
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading Whisper model '{model_size}'...")
    model = whisper.load_model(model_size)
    print(f"Transcribing: {path.name}")
    result = model.transcribe(str(path), verbose=False)

    transcript = result["text"].strip()
    stem = path.with_suffix("")

    if output_txt:
        txt_path = stem.with_suffix(".txt")
        txt_path.write_text(transcript, encoding="utf-8")
        print(f"Saved: {txt_path}")

    if output_srt:
        srt_path = stem.with_suffix(".srt")
        srt_content = _segments_to_srt(result.get("segments", []))
        srt_path.write_text(srt_content, encoding="utf-8")
        print(f"Saved: {srt_path}")

    return transcript


def _segments_to_srt(segments: list) -> str:
    """Convert Whisper segments to SRT subtitle format."""
    lines = []
    for i, seg in enumerate(segments, 1):
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()
        if not text:
            continue
        lines.append(f"{i}")
        lines.append(f"{_sec_to_srt(start)} --> {_sec_to_srt(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def _sec_to_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio with Whisper")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument(
        "-m", "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
        help="Whisper model size (default: base). Larger = more accurate, slower.",
    )
    parser.add_argument("--srt", action="store_true", help="Also write .srt subtitles with timestamps")
    parser.add_argument("--no-txt", action="store_true", help="Do not write .txt file")
    args = parser.parse_args()

    transcribe(
        args.audio,
        model_size=args.model,
        output_txt=not args.no_txt,
        output_srt=args.srt,
    )


if __name__ == "__main__":
    main()
