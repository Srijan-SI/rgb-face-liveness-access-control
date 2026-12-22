# =============================================================================
# Production Container Image — RGB Biometric Office Access Control
# Base: Python 3.12 Slim | Runtime: Gunicorn WSGI (1 worker, 8 threads)
# =============================================================================

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=5001 \
    DEEPFACE_HOME=/home/appuser

# Minimal native runtime libraries required by OpenCV, TensorFlow, psycopg2, and healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Dedicated non-root service account
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser

WORKDIR /app

# Install pinned Python dependencies first for optimal Docker layer caching
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Copy application source (excluding .env, DBs, and caches via .dockerignore/.gitignore)
COPY app ./app
COPY static ./static
COPY templates ./templates
COPY scripts ./scripts
COPY models ./models
COPY wsgi.py app.py ./

RUN mkdir -p /home/appuser/.deepface/weights && \
    chown -R appuser:appuser /app /home/appuser/.deepface

USER appuser

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5001/api/health || exit 1

# Single worker with 8 threads preserves exclusive webcam ownership while serving concurrent SSE/REST clients
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--timeout", "120", "--bind", "0.0.0.0:5001", "wsgi:app"]
