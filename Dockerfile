# Paper2Code-Agent — single image, used by both services in compose.
# Default extractor is mock; no API keys, no real Claude Code CLI,
# no HuggingFace download. The user opts into those by editing the
# compose env section or starting the image with -e flags.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PAPER2CODE_EXTRACTOR=mock

WORKDIR /app

# System deps: build-essential for any wheel that needs it,
# then strip them to keep the image small. curl is useful for
# container healthchecks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps first so we cache the layer when only source changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Project files.
COPY app/ ./app/
COPY frontend/ ./frontend/
COPY examples/ ./examples/
COPY scripts/ ./scripts/
COPY docs/ ./docs/

# Make sure generated_projects exists (git-ignored but referenced
# by the volume mount in compose). Also .cache for arxiv fetcher.
RUN mkdir -p generated_projects .cache

EXPOSE 8000 8501

# Default to the backend; compose overrides for the frontend service.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
