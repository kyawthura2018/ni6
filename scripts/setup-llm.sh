#!/usr/bin/env bash
# ni6 local-development LLM backends.
#
#   ollama  : runs natively on this machine (Apple Silicon / Metal)
#   vllm    : served on the fleet GPU box, reached through an SSH tunnel
#
# Usage:
#   scripts/setup-llm.sh ollama        install/start Ollama + pull models
#   scripts/setup-llm.sh tunnel        bring up the vLLM SSH tunnel
#   scripts/setup-llm.sh stop-tunnel   tear the tunnel down
#   scripts/setup-llm.sh status        health check both backends
#   scripts/setup-llm.sh all           (default) ollama + tunnel + status
#
# Environment:
#   VLLM_SSH_ALIAS   ssh alias of the GPU server (required for tunnel/status)
#   VLLM_PORT        local port for the tunnel (default 8000)
#   OLLAMA_MODELS    models to pull, space separated (default "qwen3.5:4b")

set -euo pipefail

VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_REMOTE="${VLLM_REMOTE:-127.0.0.1}"
VLLM_SSH_ALIAS="${VLLM_SSH_ALIAS:-${NI6_VLLM_HOST:-}}"
# shellcheck disable=SC2086  # intentional word splitting
OLLAMA_MODELS="${OLLAMA_MODELS:-qwen3.5:4b}"
PIDFILE="${TMPDIR:-/tmp}/ni6-vllm-tunnel.pid"

log()  { printf '\033[1;34m[llm]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[llm]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[llm]\033[0m %s\n' "$*" >&2; exit 1; }

have() { command -v "$1" >/dev/null 2>&1; }

wait_http() { # <url> <timeout_s> <label>
  local url=$1 timeout=$2 label=$3 waited=0
  until curl -sf -o /dev/null "$url"; do
    if (( waited >= timeout )); then die "$label not reachable at $url after ${timeout}s"; fi
    sleep 2; waited=$((waited + 2))
  done
}

setup_ollama() {
  if ! have ollama; then
    log "installing ollama"
    if have brew; then
      brew install ollama
    else
      warn "no brew found; using the ollama.com install script"
      curl -fsSL https://ollama.com/install.sh | sh
    fi
  fi

  if ! curl -sf -o /dev/null http://127.0.0.1:11434/api/version; then
    log "starting ollama server"
    if have brew && [ "$(uname -s)" = Darwin ]; then
      brew services start ollama
    else
      nohup ollama serve >/dev/null 2>&1 &
    fi
  fi
  wait_http http://127.0.0.1:11434/api/version 30 "ollama"

  local m
  # shellcheck disable=SC2086
  for m in $OLLAMA_MODELS; do
    log "pulling ollama model: $m"
    ollama pull "$m"
  done
}

tunnel_up() {
  [ -n "$VLLM_SSH_ALIAS" ] || die "set VLLM_SSH_ALIAS (ssh alias of the GPU server), e.g. VLLM_SSH_ALIAS=gpu1 $0 tunnel"
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    log "tunnel already up (pid $(cat "$PIDFILE"))"
    return
  fi

  log "opening tunnel :${VLLM_PORT} -> ${VLLM_SSH_ALIAS}:${VLLM_REMOTE}:${VLLM_PORT}"
  ssh -N \
      -o ExitOnForwardFailure=yes \
      -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 \
      -L "${VLLM_PORT}:${VLLM_REMOTE}:${VLLM_PORT}" \
      "$VLLM_SSH_ALIAS" &
  echo $! > "$PIDFILE"
  wait_http "http://127.0.0.1:${VLLM_PORT}/v1/models" 30 "vllm via tunnel"
}

tunnel_down() {
  if [ -f "$PIDFILE" ]; then
    local pid
    pid=$(cat "$PIDFILE")
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid"
      log "tunnel stopped (pid $pid)"
    else
      warn "stale pidfile, cleaning up"
    fi
    rm -f "$PIDFILE"
  else
    warn "no tunnel pidfile at $PIDFILE"
  fi
}

status() {
  if curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
    log "ollama : up  ($(curl -sf http://127.0.0.1:11434/api/version))"
  else
    warn "ollama : down -> run: $0 ollama"
  fi

  if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    local models
    models=$(curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" \
             | grep -o '"id": *"[^"]*"' | cut -d'"' -f4 | paste -sd, -)
    log "vllm   : up  on :${VLLM_PORT}  (models: ${models:-unknown})"
  else
    warn "vllm   : unreachable on :${VLLM_PORT} -> run: $0 tunnel"
  fi
}

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
}

case "${1:-all}" in
  ollama)      setup_ollama ;;
  tunnel)      tunnel_up ;;
  stop-tunnel) tunnel_down ;;
  status)      status ;;
  all)         setup_ollama; tunnel_up; status ;;
  -h|--help)   usage ;;
  *)           usage ;;
esac
