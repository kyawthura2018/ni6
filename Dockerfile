# IM-OSINT Application Dockerfile (CUDA)
# Requires base image: im-osint-base-cuda:latest
# Build & push via Podman: ./scripts/build-cuda-amd64.sh

ARG BASE_IMAGE=10.0.0.14:5000/im-osint-base-cuda:latest
FROM ${BASE_IMAGE}

WORKDIR /app

# Copy application code only (dependencies and weights are in base image)
COPY --exclude=models --exclude=deepface/.deepface --exclude=photoholmes/weights app/ /app/app/
COPY .env* /app/

# Expose port
EXPOSE 12410

# Default command
CMD ["python3", "-m", "app.main"]