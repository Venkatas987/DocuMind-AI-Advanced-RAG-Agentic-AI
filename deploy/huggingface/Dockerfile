# Single-container Dockerfile for Hugging Face Spaces (Docker SDK, port 7860)
FROM node:22-alpine AS frontend-builder
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ .
ENV BACKEND_INTERNAL_URL=http://127.0.0.1:8000
ENV NEXT_PUBLIC_API_URL=
RUN npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    QDRANT_MODE=local \
    QDRANT_PATH=/app/data/qdrant \
    STORAGE_DIR=/app/data/storage \
    HF_HUB_DISABLE_XET=1 \
    PUBLIC_DEMO_MODE=true \
    AUTO_SEED_SAMPLE_DOCS=true \
    ALLOW_PUBLIC_UPLOADS=false \
    MAX_UPLOAD_MB=10 \
    GEMINI_DAILY_CAP=300 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    nodejs \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/pyproject.toml ./
RUN pip install --upgrade pip && pip install -e ".[rerank]"

# Pre-download embedding and reranker models during Docker build (not at runtime)
RUN python -c "from sentence_transformers import SentenceTransformer; from flashrank import Ranker; SentenceTransformer('all-MiniLM-L6-v2'); Ranker(model_name='ms-marco-MiniLM-L-12-v2'); print('Models cached')"

COPY backend/app ./app
COPY deploy/huggingface/preindexed_data ./preindexed_data
COPY --from=frontend-builder /web/.next/standalone ./web
COPY --from=frontend-builder /web/.next/static ./web/.next/static
COPY deploy/huggingface/start.sh ./start.sh
RUN chmod +x ./start.sh && mkdir -p /app/data/storage /app/data/qdrant

EXPOSE 7860

CMD ["./start.sh"]
