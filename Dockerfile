# transcribr — Flask + Whisper transcription
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py transcribe.py ./
COPY static/ ./static/

# Gunicorn: 1 worker (Whisper is CPU-heavy; job state is in-memory)
ENV GUNICORN_CMD_ARGS="--bind 0.0.0.0:5000 --workers 1 --threads 2 --timeout 600"
EXPOSE 5000
CMD ["gunicorn", "app:app"]
