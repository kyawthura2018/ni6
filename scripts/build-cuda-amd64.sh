#!/bin/bash
set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Resolve project root so script works regardless of caller CWD
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Configuration
APP_NAME="im-osint-cuda"
IMAGE_TAG="${IMAGE_TAG:-immin}"
BASE_IMAGE_NAME="im-osint-base-cuda"
BASE_IMAGE_TAG="${BASE_IMAGE_TAG:-latest}"
REGISTRY_INTERNAL="${REGISTRY_INTERNAL:-host.containers.internal:1172}"
REGISTRY_TUNNEL_PORT="1172"
DEPLOY_WEBHOOK="${DEPLOY_WEBHOOK:-}"
DOCKERFILE="Dockerfile"
BASE_DOCKERFILE="Dockerfile.base.cuda"
IGNOREFILE="Dockerfile.dockerignore"
PLATFORM="linux/amd64"
APP_PORT="12410"

# Parse arguments
PULL_BASE=false
BUILD_BASE=false
PUSH_BASE=false
SKIP_BUILD=false
SKIP_PUSH=false
SKIP_DEPLOY=true
RUN_LOCAL=false
CLEAN_BUILD=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --tag)
            if [[ -z "${2:-}" ]]; then
                echo -e "${RED}Error: --tag requires a value${NC}"
                exit 1
            fi
            IMAGE_TAG="$2"
            shift 2
            ;;
        --registry)
            if [[ -z "${2:-}" ]]; then
                echo -e "${RED}Error: --registry requires a value${NC}"
                exit 1
            fi
            REGISTRY_INTERNAL="$2"
            shift 2
            ;;
        --pull-base)
            PULL_BASE=true
            shift
            ;;
        --build-base)
            BUILD_BASE=true
            shift
            ;;
        --push-base)
            PUSH_BASE=true
            shift
            ;;
        --skip-build)
            SKIP_BUILD=true
            shift
            ;;
        --skip-push)
            SKIP_PUSH=true
            shift
            ;;
        --skip-deploy)
            SKIP_DEPLOY=true
            shift
            ;;
        --deploy)
            SKIP_DEPLOY=false
            shift
            ;;
        --run-local)
            RUN_LOCAL=true
            shift
            ;;
        --clean)
            CLEAN_BUILD=true
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Build linux/amd64 CUDA Docker image for NI6 (im-osint-cuda) and push via Podman."
            echo ""
            echo "Options:"
            echo "  --tag TAG            Image tag to build/push (default: ${IMAGE_TAG})"
            echo "  --registry HOST:PORT Registry address (default: ${REGISTRY_INTERNAL})"
            echo "  --pull-base          Force re-pull base image from registry"
            echo "  --build-base         Build ${BASE_DOCKERFILE} locally instead of pulling base image"
            echo "  --push-base          Push base image to registry"
            echo "  --skip-build         Skip Docker image build"
            echo "  --skip-push          Skip pushing to registry"
            echo "  --skip-deploy        Skip deployment webhook (default)"
            echo "  --deploy             Trigger deployment webhook after push"
            echo "  --run-local          Run the container locally after build"
            echo "  --clean              Clean build (no cache)"
            echo "  --help               Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                                    # Pull base if missing, build ${APP_NAME}:${IMAGE_TAG}, and push"
            echo "  $0 --tag latest                       # Build and push ${APP_NAME}:latest"
            echo "  $0 --skip-push                        # Build only, don't push"
            echo "  $0 --clean --pull-base                # Refresh base image and clean build"
            echo "  $0 --build-base --push-base           # Build and push base image + app image"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

check_registry_tunnel() {
    if [[ "$REGISTRY_INTERNAL" == *":${REGISTRY_TUNNEL_PORT}"* ]]; then
        if ! curl -fsS --connect-timeout 3 "http://127.0.0.1:${REGISTRY_TUNNEL_PORT}/v2/" >/dev/null 2>&1; then
            echo -e "${RED}Error: Registry tunnel on 127.0.0.1:${REGISTRY_TUNNEL_PORT} is not reachable.${NC}"
            echo "Start your SSH registry tunnel forwarding local port ${REGISTRY_TUNNEL_PORT} to the registry's port 5000, for example:"
            echo "  ssh -p 2222 -N -L ${REGISTRY_TUNNEL_PORT}:127.0.0.1:5000 reguser@nebulosa.immin.io"
            echo "(with your configured registry SSH key/alias), or pass --skip-push if building offline."
            exit 1
        fi
    fi
}

echo -e "${BLUE}=== AMD64 CUDA Build for NI6 ===${NC}"
echo "Application: ${APP_NAME}:${IMAGE_TAG}"
echo "Base Image:  ${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}"
echo "Platform:    ${PLATFORM}"
echo "Registry:    ${REGISTRY_INTERNAL}"
echo "Dockerfile:  ${DOCKERFILE} (ignorefile: ${IGNOREFILE})"
echo ""

# Ensure Podman machine / backend is running
if ! podman info >/dev/null 2>&1; then
    echo -e "${YELLOW}Podman backend not running, starting podman machine...${NC}"
    podman machine start
fi

BUILD_ARGS=""
if [ "$CLEAN_BUILD" = true ]; then
    BUILD_ARGS="--no-cache"
fi

# Step 1: Prepare base image & build application image
if [ "$SKIP_BUILD" = false ]; then
    if [ "$BUILD_BASE" = true ]; then
        echo -e "${YELLOW}Step 1a: Downloading model weights & building base image (${BASE_DOCKERFILE})...${NC}"
        if [ ! -x "./scripts/download_model_weights.sh" ]; then
            echo -e "${RED}Error: ./scripts/download_model_weights.sh not found or not executable.${NC}"
            exit 1
        fi
        ./scripts/download_model_weights.sh

        podman build \
            --platform "${PLATFORM}" \
            -f "${BASE_DOCKERFILE}" \
            ${BUILD_ARGS} \
            -t "localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}" .
        echo -e "${GREEN}Base image built successfully${NC}"
    elif [ "$PULL_BASE" = true ] || ! podman image exists "localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}"; then
        echo -e "${YELLOW}Step 1a: Pulling base image ${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG} (${PLATFORM})...${NC}"
        check_registry_tunnel
        TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-true}"
        if [[ "$REGISTRY_INTERNAL" == host.containers.internal:* || "$REGISTRY_INTERNAL" == 127.0.0.1:* || "$REGISTRY_INTERNAL" == localhost:* ]]; then
            TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-false}"
        fi
        podman pull "$TLS_FLAG" --arch amd64 "${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}"
        podman tag "${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}" "localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}"
        podman rmi "${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}" >/dev/null 2>&1 || true
        echo -e "${GREEN}Base image ready as localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}${NC}"
    else
        echo -e "${YELLOW}Step 1a: Using cached base image localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}${NC}"
    fi

    if [ "$PUSH_BASE" = true ]; then
        echo -e "${YELLOW}Pushing base image to ${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}...${NC}"
        check_registry_tunnel
        TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-true}"
        if [[ "$REGISTRY_INTERNAL" == host.containers.internal:* || "$REGISTRY_INTERNAL" == 127.0.0.1:* || "$REGISTRY_INTERNAL" == localhost:* ]]; then
            TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-false}"
        fi
        podman push "$TLS_FLAG" \
            "localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}" \
            "${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}"
        echo -e "${GREEN}Base image push completed successfully${NC}"
    fi

    echo ""
    echo -e "${YELLOW}Step 1b: Building application image ${APP_NAME}:${IMAGE_TAG} (${PLATFORM})...${NC}"
    podman build \
        --platform "${PLATFORM}" \
        --pull=never \
        --layers=false \
        --ignorefile "${IGNOREFILE}" \
        --build-arg "BASE_IMAGE=localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}" \
        -f "${DOCKERFILE}" \
        ${BUILD_ARGS} \
        -t "${APP_NAME}:${IMAGE_TAG}" .
    echo -e "${GREEN}Docker build completed successfully${NC}"
else
    echo -e "${YELLOW}Skipping Docker build (using existing image)${NC}"
    if [ "$PUSH_BASE" = true ]; then
        echo -e "${YELLOW}Pushing base image to ${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}...${NC}"
        check_registry_tunnel
        TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-true}"
        if [[ "$REGISTRY_INTERNAL" == host.containers.internal:* || "$REGISTRY_INTERNAL" == 127.0.0.1:* || "$REGISTRY_INTERNAL" == localhost:* ]]; then
            TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-false}"
        fi
        podman push "$TLS_FLAG" \
            "localhost/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}" \
            "${REGISTRY_INTERNAL}/${BASE_IMAGE_NAME}:${BASE_IMAGE_TAG}"
        echo -e "${GREEN}Base image push completed successfully${NC}"
    fi
fi

echo ""

# Step 2: Tag & Push to registry
if [ "$SKIP_PUSH" = false ]; then
    echo -e "${YELLOW}Step 2: Tagging image for registry...${NC}"
    podman tag "${APP_NAME}:${IMAGE_TAG}" "localhost/${APP_NAME}:${IMAGE_TAG}"
    echo -e "${GREEN}Tagged as localhost/${APP_NAME}:${IMAGE_TAG}${NC}"
    echo ""

    echo -e "${YELLOW}Step 3: Pushing to registry ${REGISTRY_INTERNAL}...${NC}"
    check_registry_tunnel
    TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-true}"
    if [[ "$REGISTRY_INTERNAL" == host.containers.internal:* || "$REGISTRY_INTERNAL" == 127.0.0.1:* || "$REGISTRY_INTERNAL" == localhost:* ]]; then
        TLS_FLAG="--tls-verify=${REGISTRY_TLS_VERIFY:-false}"
    fi
    podman push "$TLS_FLAG" \
        "localhost/${APP_NAME}:${IMAGE_TAG}" \
        "${REGISTRY_INTERNAL}/${APP_NAME}:${IMAGE_TAG}"
    echo -e "${GREEN}Push completed successfully${NC}"
else
    echo -e "${YELLOW}Skipping push${NC}"
fi

echo ""

# Step 4: Deploy
if [ "$SKIP_DEPLOY" = false ]; then
    if [ -n "$DEPLOY_WEBHOOK" ]; then
        echo -e "${YELLOW}Step 4: Triggering deployment...${NC}"
        RESPONSE=$(curl -s -X POST "${DEPLOY_WEBHOOK}" -w "\n%{http_code}")
        HTTP_CODE=$(echo "$RESPONSE" | tail -n1)

        if [ "$HTTP_CODE" = "200" ] || [ "$HTTP_CODE" = "201" ] || [ "$HTTP_CODE" = "202" ]; then
            echo -e "${GREEN}Deployment webhook triggered successfully (HTTP $HTTP_CODE)${NC}"
        else
            echo -e "${YELLOW}Webhook returned HTTP $HTTP_CODE${NC}"
            echo "The webhook server may not be running."
            echo "To trigger manually when available:"
            echo "  curl -X POST ${DEPLOY_WEBHOOK}"
        fi
    else
        echo -e "${YELLOW}Skipping deployment (DEPLOY_WEBHOOK is not set)${NC}"
    fi
else
    echo -e "${YELLOW}Skipping deployment${NC}"
fi

echo ""

# Run locally if requested
if [ "$RUN_LOCAL" = true ]; then
    echo -e "${YELLOW}Running container locally...${NC}"
    echo "Press Ctrl+C to stop"
    echo ""
    ENV_ARGS=()
    if [ -f "${PROJECT_ROOT}/.env" ]; then
        ENV_ARGS+=(--env-file "${PROJECT_ROOT}/.env")
    fi
    podman run -i --rm --platform "${PLATFORM}" \
        -p "127.0.0.1:${APP_PORT}:${APP_PORT}" \
        "${ENV_ARGS[@]}" \
        "${APP_NAME}:${IMAGE_TAG}"
fi

echo ""
echo -e "${GREEN}=== Build Complete ===${NC}"
echo ""
echo "Image: ${APP_NAME}:${IMAGE_TAG}"
if [ "$SKIP_PUSH" = false ]; then
    echo "Registry: ${REGISTRY_INTERNAL}/${APP_NAME}:${IMAGE_TAG}"
fi
echo ""
echo "To run locally:"
echo "  podman run -i --rm --platform ${PLATFORM} -p ${APP_PORT}:${APP_PORT} --env-file .env ${APP_NAME}:${IMAGE_TAG}"
echo ""
if [ "$SKIP_DEPLOY" = false ] && [ -n "$DEPLOY_WEBHOOK" ]; then
    echo "To trigger deployment manually:"
    echo "  curl -X POST ${DEPLOY_WEBHOOK}"
fi
