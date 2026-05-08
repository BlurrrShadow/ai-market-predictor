# ─── Stage 1: Build Frontend ──────────────────────────────────────────────────
FROM node:18-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ─── Stage 2: Build Backend ───────────────────────────────────────────────────
FROM python:3.11-slim AS backend-builder
WORKDIR /build
RUN apt-get update && apt-get install -y gcc g++ libpq-dev && rm -rf /var/lib/apt/lists/*
COPY requirements/base.txt requirements/base.txt
COPY requirements/app.txt requirements/app.txt
RUN pip install --upgrade pip && pip install --prefix=/install --no-cache-dir -r requirements/app.txt

# ─── Stage 3: Runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y libpq5 curl && rm -rf /var/lib/apt/lists/*
COPY --from=backend-builder /install /usr/local

COPY app/ ./app/
COPY configs/ ./configs/
COPY models/ ./models/
COPY storage/ ./storage/
COPY .env.example .env.example

# Copy built frontend into the expected location so FastAPI can serve it
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

RUN mkdir -p logs data/raw data/processed data/features data/datasets models/saved

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app ENVIRONMENT=production PORT=8000
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
