# IM-OSINT Application Dockerfile (CUDA)
# Requires base image: im-osint-base-cuda:latest
# Build & push via Podman: ./scripts/build-cuda-amd64.sh

ARG BASE_IMAGE=10.0.0.14:5000/im-osint-base-cuda:latest
FROM ${BASE_IMAGE}

WORKDIR /app

# Copy application code only (dependencies and weights are in base image)
# Secrets / .env files must be mounted or injected at runtime via env vars, never baked in
COPY --exclude=models --exclude=deepface/.deepface --exclude=photoholmes/weights app/ /app/app/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ALLOW_RUNTIME_WEIGHT_DOWNLOAD=false

RUN id -u appuser >/dev/null 2>&1 || useradd -u 10001 -m -s /usr/sbin/nologin appuser && \
    mkdir -p /app/logs /app/temp && \
    chown -R appuser:appuser /app

USER appuser

# Expose port
EXPOSE 12410

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:12410/api/health || exit 1

# Default command
CMD ["python3", "-m", "app.main"]