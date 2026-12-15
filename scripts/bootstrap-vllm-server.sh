#!/usr/bin/env bash
# Bootstrap vLLM (Qwen3.5-4B) as a hardened systemd service on the fleet GPU
# server. Run ON the server as root:  sudo scripts/bootstrap-vllm-server.sh
#
# Encodes the 2026-10 setup:
#   - offline install from a wheel bundle (the GPU box has no egress)
#   - local model weights (no hub calls at runtime)
#   - cgroup caps sized from actual RAM/cores, so an OOM kills vLLM inside
#     its cgroup instead of taking sshd (and SSH access) with it
#   - dead-man switch on first start + fresh-login verification steps
#
# Offline preparation (from the dev Mac):
#   mkdir vllm-wheels && cd vllm-wheels
#   python3 -m pip download vllm \
#       --platform manylinux2014_x86_64 --implementation cp \
#       --python-version 3.12 --only-binary=:all: -d .
#   rsync -avP vllm-wheels/ <server>:/tmp/vllm-wheels/
#   huggingface-cli download Qwen/Qwen3.5-4B --local-dir qwen3.5-4b
#   rsync -avP qwen3.5-4b/ <server>:/opt/vllm/models/Qwen3.5-4B/
#
# Flags:
#   --repo Qwen/Qwen3.5-4B       upstream repo (only used when online)
#   --port 8000                   port vLLM binds on 127.0.0.1
#   --max-model-len 32768         context length
#   --gpu-util 0.90               fraction of VRAM vLLM may use
#   --wheels-dir /tmp/vllm-wheels wheel bundle; presence = offline mode

set -euo pipefail

MODEL_REPO="Qwen/Qwen3.5-4B"
SERVED_NAME="qwen3.5-4b"
PORT=8000
MAX_MODEL_LEN=32768
GPU_UTIL=0.90
WHEELS_DIR="/tmp/vllm-wheels"
VLLM_HOME="/opt/vllm"
SERVICE="vllm-qwen"

log()  { printf '\033[1;34m[vllm]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[vllm]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[vllm]\033[0m %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --repo)         MODEL_REPO="$2"; shift 2 ;;
    --port)         PORT="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-util)     GPU_UTIL="$2"; shift 2 ;;
    --wheels-dir)   WHEELS_DIR="$2"; shift 2 ;;
    *) die "unknown flag: $1 (see header for usage)" ;;
  esac
done

[ "$(id -u)" -eq 0 ] || die "run as root: sudo $0"
command -v curl >/dev/null 2>&1 || die "curl is required"

MODEL_DIR="$VLLM_HOME/models/${MODEL_REPO#*/}"
OFFLINE=0
if [ -d "$WHEELS_DIR" ] && ls "$WHEELS_DIR"/*.whl >/dev/null 2>&1; then
  OFFLINE=1
  log "offline mode: wheels found in $WHEELS_DIR"
fi

# ---------------------------------------------------------------- preflight
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found - install the NVIDIA driver first"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

RAM_GB=$(LC_ALL=C free -g | awk '/^Mem:/{print $2}')
CORES=$(nproc)
MEM_MAX=$((RAM_GB - 6))          # leave ~6 GB for OS + sshd
MEM_HIGH=$((MEM_MAX - 4))
CPU_QUOTA=$(((CORES - 2) * 100))
log "host: ${RAM_GB} GB RAM, ${CORES} cores -> MemoryHigh=${MEM_HIGH}G MemoryMax=${MEM_MAX}G CPUQuota=${CPU_QUOTA}%"
if [ "$MEM_MAX" -lt 8 ]; then
  warn "only ~${MEM_MAX} GB for vLLM is very tight for a 4B model:"
  warn "  add ~8 GB swap, and/or use a 4-bit AWQ build of the model"
fi

if systemctl is-active --quiet ollama 2>/dev/null; then
  warn "ollama is running and holds VRAM - stopping it"
  systemctl stop ollama
fi

# ------------------------------------------------------------------ install
PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)
[ -n "$PY" ] || die "no python3.10-3.12 found"

if [ ! -x "$VLLM_HOME/bin/pip" ]; then
  log "creating venv at $VLLM_HOME"
  "$PY" -m venv "$VLLM_HOME" || die "venv creation failed - install python3-venv"
fi

if [ "$OFFLINE" = 1 ]; then
  log "installing vllm from local wheels (no network)"
  "$VLLM_HOME/bin/pip" install --no-index --find-links="$WHEELS_DIR" vllm
else
  log "installing vllm from PyPI"
  "$VLLM_HOME/bin/pip" install vllm
fi
"$VLLM_HOME/bin/vllm" --version || true

if id vllm >/dev/null 2>&1; then
  log "user vllm already exists"
else
  useradd -r -m -d "$VLLM_HOME" -s /usr/sbin/nologin vllm
fi
mkdir -p "$VLLM_HOME/hf-cache"

# ------------------------------------------------------------------- model
if [ -f "$MODEL_DIR/config.json" ]; then
  log "using local model at $MODEL_DIR"
  MODEL_SRC="$MODEL_DIR"
else
  if [ "$OFFLINE" = 1 ]; then
    die "offline mode but no model at $MODEL_DIR - rsync the snapshot there first (see header)"
  fi
  log "downloading $MODEL_REPO (~8 GB)"
  runuser -u vllm -- env HF_HOME="$VLLM_HOME/hf-cache" \
    "$VLLM_HOME/bin/huggingface-cli" download "$MODEL_REPO" --local-dir "$MODEL_DIR"
  MODEL_SRC="$MODEL_DIR"
fi
chown -R vllm:vllm "$VLLM_HOME"

# ----------------------------------------------------------------- service
HUB_ENV="Environment=HF_HUB_OFFLINE=1"
[ "$MODEL_SRC" = "$MODEL_DIR" ] || HUB_ENV=""
EXEC_START="$VLLM_HOME/bin/vllm serve $MODEL_SRC \
--served-model-name $SERVED_NAME --host 127.0.0.1 --port $PORT --dtype bfloat16 \
--gpu-memory-utilization $GPU_UTIL --max-model-len $MAX_MODEL_LEN --max-num-seqs 16"

cat > "/etc/systemd/system/${SERVICE}.service" <<EOF
[Unit]
Description=vLLM OpenAI server - ${SERVED_NAME} (${MODEL_REPO})
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=vllm
Group=vllm
WorkingDirectory=${VLLM_HOME}
Environment=HF_HOME=${VLLM_HOME}/hf-cache
${HUB_ENV}
ExecStart=${EXEC_START}
MemoryHigh=${MEM_HIGH}G
MemoryMax=${MEM_MAX}G
CPUQuota=${CPU_QUOTA}%
OOMScoreAdjust=500
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=${VLLM_HOME}
Restart=always
RestartSec=15
TimeoutStartSec=0
TimeoutStopSec=120

[Install]
WantedBy=multi-user.target
EOF
log "wrote /etc/systemd/system/${SERVICE}.service"

# ------------------------------------------------------- sshd resilience
if systemctl cat ssh >/dev/null 2>&1; then
  mkdir -p /etc/systemd/system/ssh.service.d
  cat > /etc/systemd/system/ssh.service.d/hardening.conf <<'EOF'
[Service]
Restart=always
RestartSec=5
OOMScoreAdjust=-500
EOF
  systemctl daemon-reload
  systemctl is-enabled ssh >/dev/null 2>&1 || systemctl enable ssh
  log "sshd hardened (auto-restart, low OOM priority)"
fi

systemctl daemon-reload

# ------------------------------------------------------------- first start
if systemctl is-active --quiet "$SERVICE" && \
   curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  log "$SERVICE already running and healthy - nothing to start"
else
  log "arming dead-man switch: vLLM stops itself in 15 min unless you cancel it"
  systemctl stop vllm-killswitch.timer 2>/dev/null || true
  systemd-run --on-active=15min --unit=vllm-killswitch systemctl stop "$SERVICE"

  log "starting $SERVICE (first model load + CUDA graphs takes minutes)"
  systemctl start "$SERVICE"

  ready=0
  for _ in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then ready=1; break; fi
    if ! systemctl is-active --quiet "$SERVICE"; then
      journalctl -u "$SERVICE" -n 40 --no-pager
      die "service died during startup (see log above)"
    fi
    sleep 2
  done
  [ "$ready" = 1 ] || { journalctl -u "$SERVICE" -n 40 --no-pager; die "not ready after 600s"; }
fi

echo
log "vLLM is serving  http://127.0.0.1:${PORT}/v1  (model: $SERVED_NAME)"
cat <<'BANNER'

NEXT STEPS - do not close this SSH session yet:
  1. From a SECOND terminal, verify a fresh login still works:
       ssh <this-host> 'curl -s http://127.0.0.1:8000/v1/models'
  2. If OK, cancel the dead-man switch and enable on boot:
       sudo systemctl stop vllm-killswitch.timer
       sudo systemctl enable vllm-qwen
  3. From the dev Mac, bring up the tunnel:
       scripts/setup-llm.sh tunnel
BANNER
