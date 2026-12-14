# Lightweight production container (~210 MB RAM) for Railway / Render / Cloud Run
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    AI_ENGINE_MODE=model \
    EMBEDDING_BACKEND=gemini \
    GEMINI_EMBEDDING_MODEL=gemini-embedding-001 \
    GEMINI_MODEL=gemini-3.5-flash-lite \
    GEMINI_TIMEOUT_SECONDS=15 \
    ANONYMIZED_TELEMETRY=False

# System dependencies for ChromaDB / hnswlib / sqlite & healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for container security
RUN useradd -m -u 1000 user

WORKDIR /app

# Lightweight deploy dependencies (zero PyTorch/CUDA overhead -> ~210 MB RAM at runtime)
COPY requirements-deploy.txt /tmp/requirements-deploy.txt
RUN pip install --upgrade pip && \
    pip install -r /tmp/requirements-deploy.txt && \
    rm -f /tmp/requirements-deploy.txt

# Copy ai_engine source into /app/ai_engine so `ai_engine.*` package imports stay identical
COPY --chown=user:user . /app/ai_engine/
RUN chown -R user:user /app /home/user

USER user
ENV PYTHONPATH=/app

# Build-time baking: train intent_model.joblib (no API key needed; ChromaDB builds in ~2s at startup)
RUN python -m ai_engine.research.train_and_compare_intent

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "uvicorn ai_engine.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
