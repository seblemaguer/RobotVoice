# syntax = docker/dockerfile:1.2
FROM python:3.12-slim

LABEL Description="VoiceDesigner docker image" Version="1.0"

# espeak-ng is a synthesis engine, the libraries are what the VST3 plugins link against
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates espeak-ng libatomic1 libasound2 libcurl4 libfreetype6 libgl1 libx11-6 libxext6 libxinerama1 libxrandr2 libxcursor1 unzip wget \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# A free plugin, so that a chain can be built out of the box. Mount your own plugins on /app/VSTs to use them
RUN mkdir VSTs && cd VSTs \
    && wget -q https://tal-software.com/downloads/plugins/Tal-Vocoder-2_64_linux-2.2.1.zip \
    && unzip -q Tal-Vocoder-2_64_linux-2.2.1.zip \
    && mv TAL-Vocoder-2/* . \
    && rm Tal-Vocoder-2_64_linux-2.2.1.zip

EXPOSE 5001
# gevent workers, not threads: the VST plugins need the main thread of the process, and live streams concurrency
CMD [".venv/bin/gunicorn", "voicedesigner.server:app", "-k", "gevent", "--worker-tmp-dir", "/dev/shm", "--workers", "2", "-b", ":5001", "-t", "600"]
