"""
Sermon transcription web app — upload audio, get transcript + SRT.
Run: flask run --host=0.0.0.0  (or gunicorn for production)
"""

import os
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory, send_file

# Will load Whisper on first transcription
def run_transcription(audio_path: str, model_size: str = "base") -> tuple[str | None, str | None, str | None]:
    """Run Whisper on audio_path. Returns (txt_path, srt_path, error_message)."""
    try:
        import whisper
    except ImportError:
        return None, None, "Whisper not installed. Run: pip install openai-whisper"

    path = Path(audio_path).resolve()
    if not path.exists():
        return None, None, f"File not found: {path}"

    try:
        model = whisper.load_model(model_size)
        result = model.transcribe(str(path), verbose=False)
    except Exception as e:
        return None, None, str(e)

    transcript = result["text"].strip()
    stem = path.with_suffix("")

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

    txt_path = stem.with_suffix(".txt")
    srt_path = stem.with_suffix(".srt")
    txt_path.write_text(transcript, encoding="utf-8")
    srt_path.write_text(segments_to_srt(result.get("segments", [])), encoding="utf-8")
    return str(txt_path), str(srt_path), None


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
            "error": None,
            "created_at": time.time(),
            "filename": f.filename,
        }

    def run():
        txt_path, srt_path, err = run_transcription(str(audio_path), model_size=model)
        with jobs_lock:
            if job_id in jobs:
                if err:
                    jobs[job_id].update(status="error", error=err)
                else:
                    jobs[job_id].update(status="done", txt_path=txt_path, srt_path=srt_path)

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
    return jsonify(j)


@app.route("/api/download/<job_id>/<filename>")
def download(job_id, filename):
    if filename not in ("transcript.txt", "transcript.srt"):
        return jsonify({"error": "Invalid filename"}), 400
    with jobs_lock:
        if job_id not in jobs or jobs[job_id]["status"] != "done":
            return jsonify({"error": "Job not ready or not found"}), 404
        txt_path = jobs[job_id].get("txt_path")
        srt_path = jobs[job_id].get("srt_path")
    path = (txt_path if filename == "transcript.txt" else srt_path)
    if not path or not os.path.isfile(path):
        return jsonify({"error": "File missing"}), 404
    return send_file(path, as_attachment=True, download_name=filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
