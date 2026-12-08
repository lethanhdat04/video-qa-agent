# CPU image for the web demo and the CLI.
#   docker build -t video-qa .
#   docker run -p 8000:8000 --env-file .env -v ./data:/app/data -v hf-cache:/home/appuser/.cache video-qa
# data/ (videos and indexes) and the model cache are volumes, so the image holds code only.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp: OpenMP runtime used by CTranslate2 (faster-whisper)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY vqa ./vqa
COPY app ./app
COPY eval ./eval
COPY pyproject.toml ./

# the model cache dir must exist and belong to appuser so a fresh named volume inherits that owner
RUN useradd --create-home appuser \
    && mkdir -p /app/data /home/appuser/.cache \
    && chown -R appuser /app /home/appuser/.cache
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/videos')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
