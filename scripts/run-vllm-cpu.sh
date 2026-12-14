#!/usr/bin/env bash
# CPU-only vLLM for localhost development - no GPU required.
#
# Runs vLLM entirely on system CPU + RAM, bound to 127.0.0.1 only (never
# exposed on the network). Meant for x86_64 Linux boxes without a GPU
# (fleet machines). NOTE: PyPI has never published a macOS arm64 vLLM
# wheel (verified 2026-10-27) - on Apple Silicon this script exits with a
# pointer to Ollama instead; force a source build with VLLM_CPU_FORCE_MAC=1.
#
# Usage:
#   scripts/run-vllm-cpu.sh pull     download model weights (first time)
#   scripts/run-vllm-cpu.sh serve    start vLLM in the foreground (Ctrl-C stops)
#   scripts/run-vllm-cpu.sh status   check the local endpoint
#   scripts/run-vllm-cpu.sh all      pull (if needed) + serve
#
# Environment:
#   VLLM_MODEL      HF model id (default Qwen/Qwen3.5-0.8B - the 4B is
#                   painfully slow on CPU; set VLLM_MODEL=Qwen/Qwen3.5-4B
#                   for parity with the GPU server, needs ~16 GB free RAM)
#   VLLM_CPU_PORT   local port (default 8001, so it can run alongside the
#                   :8000 GPU-server tunnel from setup-llm.sh)
#   KV_GB           KV cache size in GiB (default 4)
#   MAX_LEN         max context length (default 8192)
#   VLLM_CPU_DTYPE  weight dtype (default float32 - CPU kernels cannot run
#                   the models' native bfloat16; try half|auto to experiment)
#   VLLM_CPU_FORCE_MAC  set to 1 to attempt a vLLM source build on Apple
#                       Silicon (no PyPI wheels exist; long compile, may fail)

set -euo pipefail

VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3.5-0.8B}"
VLLM_CPU_PORT="${VLLM_CPU_PORT:-8001}"
KV_GB="${KV_GB:-4}"
MAX_LEN="${MAX_LEN:-8192}"
VLLM_CPU_VENV="${VLLM_CPU_VENV:-$HOME/.venvs/vllm-cpu}"

BASE_URL="http://127.0.0.1:${VLLM_CPU_PORT}"

log()  { printf '\033[1;34m[vllm-cpu]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[vllm-cpu]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[vllm-cpu]\033[0m %s\n' "$*" >&2; exit 1; }

ensure_venv() {
  # PyPI has never shipped a macOS arm64 vLLM wheel (verified 2026-10-27);
  # pip would silently fall back to a long, fragile source build. Fail fast.
  if [ "$(uname -s)" = Darwin ] && [ "${VLLM_CPU_FORCE_MAC:-0}" != 1 ]; then
    die "vLLM has no macOS arm64 wheels - on this Mac use Ollama instead: scripts/setup-llm.sh ollama
  (to attempt a vLLM source build anyway: VLLM_CPU_FORCE_MAC=1 $0 ${1:-serve})"
  fi

  if [ ! -x "$VLLM_CPU_VENV/bin/vllm" ]; then
    log "creating venv at $VLLM_CPU_VENV (torch install is a few GB)"
    python3 -m venv "$VLLM_CPU_VENV"
    "$VLLM_CPU_VENV/bin/pip" install --upgrade pip
    # macOS wheels are CPU-only builds; Linux needs the cpu extra
    if [ "$(uname -s)" = Linux ]; then
      "$VLLM_CPU_VENV/bin/pip" install "vllm[cpu]" \
        || "$VLLM_CPU_VENV/bin/pip" install vllm
    else
      warn "no macOS arm64 wheels exist - attempting a source build (long compile, may fail)"
      VLLM_TARGET_DEVICE=cpu "$VLLM_CPU_VENV/bin/pip" install vllm
    fi
  fi
}

pull() {
  ensure_venv
  log "downloading $VLLM_MODEL"
  "$VLLM_CPU_VENV/bin/huggingface-cli" download "$VLLM_MODEL"
}

serve() {
  ensure_venv
  command -v nvidia-smi >/dev/null 2>&1 && \
    warn "an NVIDIA GPU is present - the GPU path (bootstrap-vllm-server.sh) will be much faster"

  # CPU kernels can't run the models' native bfloat16 (Apple Silicon has no
  # bf16 CPU hardware) - force fp32 unless the user overrides
  DTYPE_ARGS=(--dtype "${VLLM_CPU_DTYPE:-float32}")

  # keep the Mac usable: pin compute threads to the performance cores only
  if [ "$(uname -s)" = Darwin ] && [ -z "${OMP_NUM_THREADS:-}" ]; then
    export OMP_NUM_THREADS="$(sysctl -n hw.perflevel0.logicalcpu 2>/dev/null || sysctl -n hw.ncpu)"
  fi

  log "serving $VLLM_MODEL on ${BASE_URL} (cpu, ${KV_GB} GiB KV cache)"
  log "stop with Ctrl-C"
  exec env VLLM_CPU_KVCACHE_SPACE="$KV_GB" \
    "$VLLM_CPU_VENV/bin/vllm" serve "$VLLM_MODEL" \
      --device cpu \
      --host 127.0.0.1 \
      --port "$VLLM_CPU_PORT" \
      --max-model-len "$MAX_LEN" \
      --max-num-seqs 4 \
      "${DTYPE_ARGS[@]}"
}

status() {
  if curl -sf "$BASE_URL/v1/models" >/dev/null 2>&1; then
    local models
    models=$(curl -sf "$BASE_URL/v1/models" | grep -o '"id": *"[^"]*"' | cut -d'"' -f4 | paste -sd, -)
    log "up on ${BASE_URL}  (models: ${models:-unknown})"
  else
    die "not reachable on ${BASE_URL} -> run: $0 serve"
  fi
}

case "${1:-all}" in
  pull)   pull ;;
  serve)  serve ;;
  status) status ;;
  all)
    [ -x "$VLLM_CPU_VENV/bin/vllm" ] || pull
    serve
    ;;
  *) die "unknown command: $1 (usage: pull|serve|status|all)" ;;
esac
