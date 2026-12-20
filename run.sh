#!/usr/bin/env bash
# Single-command lifecycle CLI for Mistral 5 Nano 95B-A7B on 2x AMD Radeon AI PRO R9700 (gfx1201).
# Matches the exact verified 03e39d5c production launch flags (512K 3-tier NVMe KV, 16 slots, MTP3 +
# 4-bit MTP head, placement=vram, mtp_batch_depth=2, 2-stream dag_overlap=on, auto_continue=on,
# direct VRAM P2P AllReduce, and Pixtral CPU vision sidecar at 0.00 GiB GPU VRAM).
#
# Usage:
#   ./run.sh start [options]   Preflight, fetch weights & build engine if needed, start server
#   ./run.sh stop              Cleanly stop server & Pixtral vision sidecar and release port
#   ./run.sh status            Show PIDs, /v1/models health, GPU VRAM, and log paths
#   ./run.sh logs [-f] [-n N]  Inspect server logs (default: last 50 lines)
#   ./run.sh check             Run Ubuntu + ROCm + 2x R9700 preflight checks only
#
# Environment overrides (all optional):
#   MODELS_ROOT=$HOME/models                Parent directory for fetched models
#   MODEL_DIR=...                           Explicit checkpoint directory (overrides MODELS_ROOT)
#   VISION_MODEL_DIR=...                    Optional directory with Pixtral vision.safetensors
#   ENGINE_DIR=$HOME/src/tensorfold-mistral5  TensorFold checkout/build directory
#   SERVER_BIN=...                          Prebuilt mistral5-hip-server binary (skips setup.sh)
#   KERNELS_DIR=...                         Prebuilt gfx1201 .hsaco directory
#   HOST=0.0.0.0                            HTTP server bind address (default: 0.0.0.0)
#   PORT=8080                               HTTP server port (default: 8080)
#   NAME=mistral5-nano                      Served OpenAI model name (default: mistral5-nano)
#   DEVICES=0,1                             Two discrete R9700 GPU ordinals (default: 0,1)
#   CONTEXT=512000                          Max context length (default: 512000)
#   PARALLEL=16                             Max concurrent slots (default: 16)
#   MTP_DEPTH=3                             MTP speculation depth (default: 3; 0 disables)
#   MTP_HEAD_BITS=4                         MTP draft-head bitwidth (2, 4, or 8; default: 4)
#   KV_DIR=./prompt-cache                   NVMe directory for 512K 3-tier KV spill files
#   VISION_HOST=127.0.0.1                   Pixtral sidecar host (default: 127.0.0.1)
#   VISION_PORT=18950                       Pixtral sidecar port (default: 18950)
#   VISION_PYTHON=python3                   Python with torch+safetensors for Pixtral sidecar
#   STATE_DIR=./.run                        PID and log directory (default: ./.run)
#   STARTUP_TIMEOUT=300                     Seconds to wait for /v1/models readiness
#   SKIP_FETCH=0                            Set to 1 to skip fetch.sh
#   SKIP_PREFLIGHT=0                        Set to 1 to skip preflight checks
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)

MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
CHECKPOINT_SUBDIR="NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8"
MODEL_DIR="${MODEL_DIR:-}"
VISION_MODEL_DIR="${VISION_MODEL_DIR:-}"
ENGINE_DIR="${ENGINE_DIR:-$HOME/src/tensorfold-mistral5}"
SERVER_BIN="${SERVER_BIN:-}"
KERNELS_DIR="${KERNELS_DIR:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
NAME="${NAME:-mistral5-nano}"
DEVICES="${DEVICES:-0,1}"
CONTEXT="${CONTEXT:-512000}"
PARALLEL="${PARALLEL:-16}"
MTP_DEPTH="${MTP_DEPTH:-3}"
MTP_HEAD_BITS="${MTP_HEAD_BITS:-4}"
KV_DIR="${KV_DIR:-$here/prompt-cache}"
VISION_HOST="${VISION_HOST:-127.0.0.1}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_PYTHON="${VISION_PYTHON:-python3}"
STATE_DIR="${STATE_DIR:-$here/.run}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
SKIP_FETCH="${SKIP_FETCH:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
POLICY="${POLICY:-}"

NO_VISION=0
NO_MTP=0
FOREGROUND=0

PID_FILE="$STATE_DIR/server.pid"
SIDECAR_PID_FILE="$STATE_DIR/sidecar.pid"
ENV_FILE="$STATE_DIR/server.env"
LOG_FILE="$STATE_DIR/server.log"
SIDECAR_LOG_FILE="$STATE_DIR/sidecar.log"

usage() {
  cat <<'EOF'
Usage: ./run.sh <command> [options]

Commands:
  start      Preflight checks, fetch weights & build engine if needed, start 2x R9700 server
  stop       Cleanly stop server and Pixtral vision sidecar
  status     Show PIDs, /v1/models health, GPU VRAM, and log paths
  logs       Show server logs (-f / --follow to stream, -n LINES for count)
  check      Run Ubuntu + ROCm + 2x R9700 preflight checks only
  help       Show this message

Start options:
  --host ADDR             Bind address (default: 0.0.0.0)
  --port PORT             Listen port (default: 8080)
  --name MODEL            Served OpenAI model name (default: mistral5-nano)
  --model-dir DIR         Explicit checkpoint directory (default: $HOME/models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8)
  --vision-model-dir DIR  Directory containing Pixtral vision.safetensors (optional)
  --engine-dir DIR        TensorFold build directory (default: $HOME/src/tensorfold-mistral5)
  --kv-dir DIR            NVMe directory for 512K KV spill files (default: ./prompt-cache)
  --no-vision             Disable Pixtral vision sidecar
  --no-mtp                Disable MTP3 speculative decoding (plain decode)
  --foreground            Run in foreground instead of backgrounding

Examples:
  ./run.sh start
  VISION_MODEL_DIR=$HOME/models/NemoChonk-Nano-95B-A7B-Preview ./run.sh start
  PORT=18089 ./run.sh start --foreground
  ./run.sh status
  ./run.sh logs -f
  ./run.sh stop
EOF
}

say()  { printf '[r9700x2] %s\n' "$*"; }
warn() { printf '[r9700x2] WARNING: %s\n' "$*" >&2; }
die()  { printf '[r9700x2] ERROR: %s\n' "$*" >&2; exit 1; }

probe_host_for() {
  case "$1" in
    0.0.0.0|::|"[::]"|"") printf '127.0.0.1' ;;
    *) printf '%s' "$1" ;;
  esac
}

pid_alive() {
  local p=$1
  [ -n "$p" ] && [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null
}

read_pid() {
  local f=$1
  [ -f "$f" ] && tr -d '[:space:]' < "$f" || true
}

port_in_use() {
  local h=$1 p=$2
  python3 - "$h" "$p" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect((sys.argv[1], int(sys.argv[2])))
    sys.exit(0)
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}

endpoint_healthy() {
  local h=$1 p=$2
  curl -fsS --max-time 2 "http://${h}:${p}/v1/models" >/dev/null 2>&1
}

run_preflight() {
  local mode=${1:-start}
  say "running preflight checks..."
  [ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || die "expected Linux x86_64, got $(uname -s) $(uname -m)"
  for t in git curl python3 sha256sum; do
    command -v "$t" >/dev/null 2>&1 || die "missing required tool: $t"
  done
  if [ -e /dev/kfd ]; then
    [ -r /dev/kfd ] && [ -w /dev/kfd ] || warn "/dev/kfd is not r/w for $(id -un); add user to video/render groups"
  else
    warn "/dev/kfd not found — ROCm kernel driver may not be installed"
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    local gpus
    gpus=$(rocminfo 2>/dev/null | grep -c 'gfx1201' || true)
    say "detected $gpus gfx1201 GPU agent(s) via rocminfo"
    if [ "$gpus" -lt 2 ] && [ "$mode" = "start" ]; then
      warn "fewer than 2 gfx1201 GPUs reported by rocminfo (found $gpus); TP2 expects 2x R9700"
    fi
  else
    warn "rocminfo not on PATH (continuing)"
  fi
  if command -v hipcc >/dev/null 2>&1 || [ -x /opt/rocm/bin/hipcc ] || [ -x /opt/rocm/core/bin/hipcc ]; then
    say "ROCm HIP compiler available"
  else
    warn "hipcc not found in standard paths (needed unless SERVER_BIN and KERNELS_DIR are prebuilt)"
  fi
}

vision_weights_available() {
  local mdir=$1 vdir=$2
  [ -f "$mdir/vision.safetensors" ] && return 0
  [ -n "$vdir" ] && { [ -f "$vdir/vision.safetensors" ] || [ -f "$vdir/model.safetensors.index.json" ]; } && return 0
  return 1
}

vision_python_ready() {
  "$VISION_PYTHON" -c "import torch, safetensors" >/dev/null 2>&1
}

cmd_start() {
  mkdir -p "$STATE_DIR" "$KV_DIR"

  local existing_pid
  existing_pid=$(read_pid "$PID_FILE")
  if pid_alive "$existing_pid"; then
    die "server already running (PID $existing_pid). Run ./run.sh status or ./run.sh stop first."
  fi

  local probe_host
  probe_host=$(probe_host_for "$HOST")
  if port_in_use "$probe_host" "$PORT"; then
    die "port ${probe_host}:${PORT} is already in use; stop the existing process or pass --port"
  fi

  if [ "$SKIP_PREFLIGHT" != "1" ]; then
    run_preflight start
  fi

  # 1. Ensure model weights exist
  if [ -z "$MODEL_DIR" ]; then
    MODEL_DIR="$MODELS_ROOT/$CHECKPOINT_SUBDIR"
    if [ "$SKIP_FETCH" != "1" ]; then
      "$here/fetch.sh" "$MODELS_ROOT"
    fi
  elif [ "$SKIP_FETCH" != "1" ] && [ ! -f "$MODEL_DIR/model.safetensors.index.json" ]; then
    die "MODEL_DIR ($MODEL_DIR) has no model.safetensors.index.json; run ./fetch.sh or set MODEL_DIR"
  fi
  [ -d "$MODEL_DIR" ] || die "MODEL_DIR does not exist: $MODEL_DIR"

  # 2. Ensure engine binary + 71 .hsaco kernels are built
  if [ -z "$SERVER_BIN" ]; then
    SERVER_BIN="$ENGINE_DIR/zig-out/bin/mistral5-hip-server"
  fi
  if [ -z "$KERNELS_DIR" ]; then
    KERNELS_DIR="$ENGINE_DIR/zig-out/kernels"
  fi
  if [ ! -x "$SERVER_BIN" ] || [ ! -f "$KERNELS_DIR/mistral5_wave45_mxfp4_w2.hsaco" ]; then
    say "engine not built yet at $ENGINE_DIR — running ./setup.sh..."
    "$here/setup.sh" "$ENGINE_DIR"
  fi
  [ -x "$SERVER_BIN" ] || die "missing executable SERVER_BIN: $SERVER_BIN"
  [ -d "$KERNELS_DIR" ] || die "missing KERNELS_DIR: $KERNELS_DIR"

  # 3. Decide vision sidecar mode
  local use_vision=0
  if [ "$NO_VISION" = "0" ]; then
    if vision_weights_available "$MODEL_DIR" "$VISION_MODEL_DIR" && vision_python_ready; then
      use_vision=1
    elif ! vision_weights_available "$MODEL_DIR" "$VISION_MODEL_DIR"; then
      warn "vision.safetensors not found in $MODEL_DIR (Kusuriya 3.25bpw is text+MTP); starting with --no-vision."
      warn "To enable Pixtral vision (0.00 GiB GPU VRAM), place vision.safetensors in MODEL_DIR or set VISION_MODEL_DIR=/path/to/base-checkpoint."
    else
      warn "$VISION_PYTHON lacks torch/safetensors; starting with --no-vision (set VISION_PYTHON to a venv with torch+safetensors to enable Pixtral)."
    fi
  fi

  local policy_str
  if [ -n "$POLICY" ]; then
    policy_str="$POLICY"
  else
    policy_str="kv=nvme,kv_dir=${KV_DIR},placement=vram,mtp_batch_depth=2,dag_overlap=on,auto_continue=on"
  fi

  local server_cmd=(
    "$SERVER_BIN" serve "$MODEL_DIR"
    --kernels "$KERNELS_DIR"
    --host "$HOST"
    --port "$PORT"
    --tp 2
    --devices "$DEVICES"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --prompt-cache-disk "$KV_DIR"
    --prompt-cache-gib 15
    --policy "$policy_str"
    --name "$NAME"
    --no-update-check
  )

  if [ "$NO_MTP" = "1" ] || [ "$MTP_DEPTH" = "0" ]; then
    server_cmd+=(--no-mtp)
  else
    server_cmd+=(--mtp-depth "$MTP_DEPTH" --mtp-head-bits "$MTP_HEAD_BITS")
  fi

  if [ "$use_vision" = "1" ]; then
    server_cmd+=(--vision --vision-endpoint "${VISION_HOST}:${VISION_PORT}")
  else
    server_cmd+=(--no-vision)
  fi

  export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-$DEVICES}"
  unset HIP_VISIBLE_DEVICES

  # Start Pixtral CPU vision sidecar if enabled
  local sidecar_pid=""
  if [ "$use_vision" = "1" ]; then
    local sidecar_cmd=(
      "$VISION_PYTHON" "$here/scripts/vision/pixtral_sidecar.py"
      --model "$MODEL_DIR"
      --host "$VISION_HOST"
      --port "$VISION_PORT"
      --device cpu
      --idle-unload-s 300
    )
    if [ -n "$VISION_MODEL_DIR" ]; then
      sidecar_cmd+=(--vision-model "$VISION_MODEL_DIR")
    fi
    say "starting Pixtral CPU vision sidecar on ${VISION_HOST}:${VISION_PORT} (0.00 GiB GPU VRAM)..."
    nohup "${sidecar_cmd[@]}" >"$SIDECAR_LOG_FILE" 2>&1 </dev/null &
    sidecar_pid=$!
    printf '%s\n' "$sidecar_pid" > "$SIDECAR_PID_FILE"
  fi

  if [ "$FOREGROUND" = "1" ]; then
    cleanup_fg() {
      if [ -n "$sidecar_pid" ] && pid_alive "$sidecar_pid"; then
        kill "$sidecar_pid" 2>/dev/null || true
        wait "$sidecar_pid" 2>/dev/null || true
      fi
      rm -f "$SIDECAR_PID_FILE"
    }
    trap cleanup_fg EXIT INT TERM
    say "starting mistral5-hip-server in foreground on http://${probe_host}:${PORT}/v1 ..."
    "${server_cmd[@]}"
    return 0
  fi

  say "starting mistral5-hip-server on http://${probe_host}:${PORT}/v1 (logs: $LOG_FILE)..."
  nohup "${server_cmd[@]}" >"$LOG_FILE" 2>&1 </dev/null &
  local spid=$!
  printf '%s\n' "$spid" > "$PID_FILE"
  cat > "$ENV_FILE" <<EOF
HOST=$HOST
PORT=$PORT
NAME=$NAME
MODEL_DIR=$MODEL_DIR
VISION_ENABLED=$use_vision
VISION_HOST=$VISION_HOST
VISION_PORT=$VISION_PORT
EOF

  local elapsed=0
  while [ "$elapsed" -lt "$STARTUP_TIMEOUT" ]; do
    if ! pid_alive "$spid"; then
      warn "server exited during startup; last 40 lines of $LOG_FILE:"
      tail -n 40 "$LOG_FILE" >&2 || true
      cmd_stop >/dev/null 2>&1 || true
      die "mistral5-hip-server failed to start"
    fi
    if endpoint_healthy "$probe_host" "$PORT"; then
      say "READY (PID $spid) -> http://${probe_host}:${PORT}/v1 (model: $NAME)"
      cat <<EOF

Test with:
  curl -s http://${probe_host}:${PORT}/v1/chat/completions \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"${NAME}","messages":[{"role":"user","content":"What is 17 * 23?"}],"max_tokens":64,"temperature":0}'

Manage:
  ./run.sh status
  ./run.sh logs -f
  ./run.sh stop
EOF
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  warn "timed out waiting ${STARTUP_TIMEOUT}s for /v1/models; check ./run.sh logs"
  exit 1
}

cmd_stop() {
  local spid sidecar_pid
  spid=$(read_pid "$PID_FILE")
  sidecar_pid=$(read_pid "$SIDECAR_PID_FILE")

  if pid_alive "$spid"; then
    say "stopping mistral5-hip-server (PID $spid)..."
    kill "$spid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      pid_alive "$spid" || break
      sleep 1
    done
    if pid_alive "$spid"; then
      warn "server PID $spid did not exit cleanly; sending SIGKILL"
      kill -9 "$spid" 2>/dev/null || true
    fi
  else
    say "server not running"
  fi

  if pid_alive "$sidecar_pid"; then
    say "stopping Pixtral vision sidecar (PID $sidecar_pid)..."
    kill "$sidecar_pid" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      pid_alive "$sidecar_pid" || break
      sleep 1
    done
    pid_alive "$sidecar_pid" && kill -9 "$sidecar_pid" 2>/dev/null || true
  fi

  rm -f "$PID_FILE" "$SIDECAR_PID_FILE" "$ENV_FILE"
  say "stopped"
}

cmd_status() {
  local spid sidecar_pid h p
  spid=$(read_pid "$PID_FILE")
  sidecar_pid=$(read_pid "$SIDECAR_PID_FILE")
  h=$HOST
  p=$PORT
  if [ -f "$ENV_FILE" ]; then
    # shellcheck source=/dev/null
    source "$ENV_FILE"
    h=$HOST
    p=$PORT
  fi
  local probe_host
  probe_host=$(probe_host_for "$h")

  if pid_alive "$spid"; then
    say "server: running (PID $spid)"
    if endpoint_healthy "$probe_host" "$p"; then
      say "endpoint: healthy at http://${probe_host}:${p}/v1/models"
    else
      say "endpoint: starting/unhealthy at http://${probe_host}:${p}/v1/models"
    fi
  else
    say "server: stopped"
  fi

  if pid_alive "$sidecar_pid"; then
    say "vision sidecar: running (PID $sidecar_pid on ${VISION_HOST}:${VISION_PORT})"
  else
    say "vision sidecar: stopped"
  fi
  say "logs: $LOG_FILE"
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showmeminfo vram 2>/dev/null || true
  fi
}

cmd_logs() {
  local follow=0 lines=50
  while [ $# -gt 0 ]; do
    case "$1" in
      -f|--follow) follow=1; shift ;;
      -n)          [ $# -ge 2 ] || die "-n needs a line count"; lines=$2; shift 2 ;;
      -h|--help)   usage; return 0 ;;
      *)           die "logs: unknown option '$1'" ;;
    esac
  done
  [ -f "$LOG_FILE" ] || die "no log file yet: $LOG_FILE"
  if [ "$follow" = "1" ]; then
    tail -n "$lines" -f "$LOG_FILE"
  else
    tail -n "$lines" "$LOG_FILE"
  fi
}

main() {
  local sub=${1:-help}
  shift || true
  case "$sub" in
    start)
      while [ $# -gt 0 ]; do
        case "$1" in
          --host)             [ $# -ge 2 ] || die "--host needs a value"; HOST=$2; shift 2 ;;
          --port)             [ $# -ge 2 ] || die "--port needs a value"; PORT=$2; shift 2 ;;
          --name)             [ $# -ge 2 ] || die "--name needs a value"; NAME=$2; shift 2 ;;
          --model-dir)        [ $# -ge 2 ] || die "--model-dir needs a value"; MODEL_DIR=$2; shift 2 ;;
          --vision-model-dir) [ $# -ge 2 ] || die "--vision-model-dir needs a value"; VISION_MODEL_DIR=$2; shift 2 ;;
          --engine-dir)       [ $# -ge 2 ] || die "--engine-dir needs a value"; ENGINE_DIR=$2; shift 2 ;;
          --kv-dir)           [ $# -ge 2 ] || die "--kv-dir needs a value"; KV_DIR=$2; shift 2 ;;
          --no-vision)        NO_VISION=1; shift ;;
          --no-mtp)           NO_MTP=1; shift ;;
          --foreground)       FOREGROUND=1; shift ;;
          -h|--help)          usage; return 0 ;;
          *)                  die "start: unknown option '$1'" ;;
        esac
      done
      cmd_start
      ;;
    stop)   cmd_stop ;;
    status) cmd_status ;;
    logs)   cmd_logs "$@" ;;
    check)  run_preflight check ;;
    help|-h|--help) usage ;;
    *)
      echo "[r9700x2] unknown command: $sub" >&2
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
