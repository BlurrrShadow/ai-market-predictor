# ─── Stage 1: Builder ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install requirements
COPY requirements/base.txt requirements/base.txt
COPY requirements/worker.txt requirements/worker.txt

RUN pip install --upgrade pip \
    && pip install --prefix=/install --no-cache-dir -r requirements/worker.txt


# ─── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install only runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY app/           ./app/
COPY workers/       ./workers/
COPY configs/       ./configs/
COPY models/        ./models/
COPY data_pipeline/ ./data_pipeline/
COPY storage/       ./storage/
COPY scripts/       ./scripts/
COPY .env.example   .env.example

# Create necessary directories
RUN mkdir -p \
    logs \
    data/raw \
    data/processed \
    data/features \
    data/datasets \
    models/saved/today \
    models/saved/weekly \
    models/saved/monthly \
    models/saved/quarterly \
    models/saved/yearly

# ─── Non-root user ────────────────────────────────────────────────────────────
RUN groupadd -r workeruser && useradd -r -g workeruser workeruser
RUN chown -R workeruser:workeruser /app
USER workeruser

# ─── Environment ──────────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    ENVIRONMENT=production \
    # Celery tuning
    CELERY_WORKER_CONCURRENCY=4 \
    CELERY_WORKER_MAX_TASKS_PER_CHILD=100 \
    CELERY_WORKER_PREFETCH_MULTIPLIER=1

# ─── Health Check ─────────────────────────────────────────────────────────────
# Celery inspect ping — checks worker is alive and consuming tasks
HEALTHCHECK --interval=60s --timeout=20s --start-period=30s --retries=3 \
    CMD celery -A workers.pipeline_worker inspect ping \
        --destination celery@$$HOSTNAME \
        --timeout 10 || exit 1

# ─── Entrypoint ───────────────────────────────────────────────────────────────
CMD ["celery", \
     "-A", "workers.pipeline_worker", \
     "worker", \
     "--loglevel=info", \
     "--concurrency=4", \
     "--max-tasks-per-child=100", \
     "--prefetch-multiplier=1", \
     "-Q", "pipeline,training,default"]
