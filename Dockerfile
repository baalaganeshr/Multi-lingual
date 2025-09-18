# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
COPY requirements-paddle.txt ./

RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install torch==2.5.1+cpu torchvision==0.20.1+cpu torchaudio==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu \
    && pip install paddlepaddle==3.1.1 \
    && pip install -r requirements-paddle.txt

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY README.md ./

RUN mkdir -p data outputs

ENTRYPOINT ["python", "-m", "src.pipeline"]



