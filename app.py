"""
Sermon transcription web app — upload audio, get transcript + SRT.
Run: flask run --host=0.0.0.0  (or gunicorn for production)
"""

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from flask import Flask, jsonify, request, send_from_directory, send_file

# Chunk size in seconds (Whisper's native window)
CHUNK_SEC = 30
SAMPLE_RATE = 16000


def run_transcription(
    audio_path: str,
    model_size: str = "base",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Run Whisper on audio_path in chunks; report progress. Returns (txt_path, srt_path, md_path, error_message)."""
    try:
        import whisper
    except ImportError:
        return None, None, None, "Whisper not installed. Run: pip install openai-whisper"

    path = Path(audio_path).resolve()
    if not path.exists():
        return None, None, None, f"File not found: {path}"

    def sec_to_srt(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    def segments_to_srt(segments: list) -> str:
        lines = []
        for i, seg in enumerate(segments, 1):
            start, end = seg["start"], seg["end"]
            text = seg["text"].strip()
            if not text:
                continue
            lines.append(f"{i}")
            lines.append(f"{sec_to_srt(start)} --> {sec_to_srt(end)}")
            lines.append(text)
            lines.append("")
        return "\n".join(lines)

    try:
        model = whisper.load_model(model_size)
        audio = whisper.load_audio(str(path))
    except Exception as e:
        return None, None, None, str(e)

    if audio.size == 0:
        return None, None, None, "Audio file has no content"

    chunk_samples = CHUNK_SEC * SAMPLE_RATE
    n_chunks = max(1, (len(audio) + chunk_samples - 1) // chunk_samples)
    all_text_parts: list[str] = []
    all_segments: list[dict] = []
    stem = path.with_suffix("")

    for i in range(n_chunks):
        start = i * chunk_samples
        end = min(start + chunk_samples, len(audio))
        chunk = audio[start:end]
        if chunk.size == 0:
            continue
        try:
            result = model.transcribe(chunk, verbose=False)
        except Exception as e:
            return None, None, None, str(e)
        text = (result.get("text") or "").strip()
        all_text_parts.append(text)
        offset = i * CHUNK_SEC
        for seg in result.get("segments", []):
            all_segments.append({
                "start": seg["start"] + offset,
                "end": seg["end"] + offset,
                "text": seg.get("text", ""),
            })
        partial = " ".join(all_text_parts).strip()
        if progress_callback:
            progress_callback(i + 1, n_chunks, partial)

    transcript = " ".join(all_text_parts).strip()
    txt_path = stem.with_suffix(".txt")
    srt_path = stem.with_suffix(".srt")
    md_path = stem.with_suffix(".md")
    txt_path.write_text(transcript, encoding="utf-8")
    srt_path.write_text(segments_to_srt(all_segments), encoding="utf-8")
    md_path.write_text("# Transcript\n\n" + transcript, encoding="utf-8")
    return str(txt_path), str(srt_path), str(md_path), None


app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB
app.config["UPLOAD_EXTENSIONS"] = {".mp3", ".mp4", ".m4a", ".wav", ".webm", ".ogg", ".flac"}

BASE = Path(__file__).resolve().parent
JOBS_DIR = BASE / "jobs"
JOBS_DIR.mkdir(exist_ok=True)

# In-memory job state (fine for single-instance homelab)
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()


def ensure_job_dir(job_id: str) -> Path:
    d = JOBS_DIR / job_id
    d.mkdir(exist_ok=True)
    return d


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "No selected file"}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in app.config["UPLOAD_EXTENSIONS"]:
        return jsonify({"error": f"Unsupported format. Use: {', '.join(app.config['UPLOAD_EXTENSIONS'])}"}), 400

    job_id = str(uuid.uuid4())
    job_dir = ensure_job_dir(job_id)
    safe_name = "audio" + ext
    audio_path = job_dir / safe_name
    f.save(str(audio_path))

    model = request.form.get("model", "base").strip() or "base"
    if model not in ("tiny", "base", "small", "medium", "large", "large-v2", "large-v3"):
        model = "base"

    with jobs_lock:
        jobs[job_id] = {
            "status": "processing",
            "txt_path": None,
            "srt_path": None,
            "md_path": None,
            "transcript": None,
            "progress_segment": 0,
            "progress_total": 0,
            "partial_transcript": "",
            "error": None,
            "created_at": time.time(),
            "filename": f.filename,
        }

    def progress_callback(segment: int, total: int, partial: str) -> None:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["progress_segment"] = segment
                jobs[job_id]["progress_total"] = total
                jobs[job_id]["partial_transcript"] = partial

    def run():
        txt_path, srt_path, md_path, err = run_transcription(
            str(audio_path), model_size=model, progress_callback=progress_callback
        )
        with jobs_lock:
            if job_id in jobs:
                if err:
                    jobs[job_id].update(status="error", error=err)
                else:
                    transcript_text = Path(txt_path).read_text(encoding="utf-8") if txt_path else ""
                    jobs[job_id].update(
                        status="done",
                        txt_path=txt_path,
                        srt_path=srt_path,
                        md_path=md_path,
                        transcript=transcript_text,
                    )

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def status(job_id):
    with jobs_lock:
        if job_id not in jobs:
            return jsonify({"error": "Job not found"}), 404
        j = jobs[job_id].copy()
    if j["status"] == "done":
        j["download_txt"] = f"/api/download/{job_id}/transcript.txt"
        j["download_srt"] = f"/api/download/{job_id}/transcript.srt"
        j["download_md"] = f"/api/download/{job_id}/transcript.md"
    return jsonify(j)


@app.route("/api/download/<job_id>/<filename>")
def download(job_id, filename):
    if filename not in ("transcript.txt", "transcript.srt", "transcript.md"):
        return jsonify({"error": "Invalid filename"}), 400
    with jobs_lock:
        if job_id not in jobs or jobs[job_id]["status"] != "done":
            return jsonify({"error": "Job not ready or not found"}), 404
        txt_path = jobs[job_id].get("txt_path")
        srt_path = jobs[job_id].get("srt_path")
        md_path = jobs[job_id].get("md_path")
    path = (
        txt_path if filename == "transcript.txt"
        else srt_path if filename == "transcript.srt"
        else md_path
    )
    if not path or not os.path.isfile(path):
        return jsonify({"error": "File missing"}), 404
    return send_file(path, as_attachment=True, download_name=filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
