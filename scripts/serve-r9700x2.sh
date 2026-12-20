#!/usr/bin/env bash
# Production launcher for Mistral 5 Nano 95B-A7B on 2x AMD Radeon AI PRO R9700 (TensorFold HIP 03e39d5c).
# Matches the exact flags verified in results/bb_03e39d5c.json (all features ON: 512K NVMe KV,
# 16 concurrent slots, MTP3 + 4-bit MTP head, placement=vram, mtp_batch_depth=2, dag_overlap=on,
# auto_continue=on, direct P2P VRAM AllReduce, and Pixtral CPU vision sidecar).
#
# Parameterized purely via environment variables (no hardcoded private paths or hosts):
#   SERVER_BIN       Path to mistral5-hip-server binary (required)
#   KERNELS_DIR      Path to compiled gfx1201 .hsaco kernels directory (required)
#   MODEL_DIR        Path to quantized EXL3-INT8 checkpoint directory (required)
#   VISION_MODEL_DIR Optional fallback dir containing vision.safetensors (default: MODEL_DIR)
#   VISION_PYTHON    Python interpreter with torch+safetensors for pixtral_sidecar.py (default: python3)
#   START_SIDECAR    Start pixtral_sidecar.py automatically if 1 (default: 1)
#   VISION_HOST      Sidecar bind host (default: 127.0.0.1)
#   VISION_PORT      Sidecar TCP port (default: 18950)
#   HOST             HTTP server bind address (default: 0.0.0.0)
#   PORT             HTTP server port (default: 8080)
#   MODEL_NAME       Served OpenAI model name (default: mistral5-nano)
#   KV_DIR           NVMe directory for 512K 3-tier KV spill files (default: ./prompt-cache)
#   DEVICES          Comma-separated HIP device ordinals (default: 0,1)
#   CONTEXT          Max context length (default: 512000)
#   PARALLEL         Max concurrent slots (default: 16)
#   MTP_DEPTH        Native MTP speculation depth (default: 3)
#   MTP_HEAD_BITS    MTP draft-head bitwidth (2, 4, or 8; default: 4)
#   POLICY           Exact 03e39d5c HIP policy string
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SERVER_BIN="${SERVER_BIN:-}"
KERNELS_DIR="${KERNELS_DIR:-}"
MODEL_DIR="${MODEL_DIR:-}"
VISION_MODEL_DIR="${VISION_MODEL_DIR:-}"
VISION_PYTHON="${VISION_PYTHON:-python3}"
START_SIDECAR="${START_SIDECAR:-1}"
VISION_HOST="${VISION_HOST:-127.0.0.1}"
VISION_PORT="${VISION_PORT:-18950}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
MODEL_NAME="${MODEL_NAME:-mistral5-nano}"
KV_DIR="${KV_DIR:-./prompt-cache}"
DEVICES="${DEVICES:-0,1}"
CONTEXT="${CONTEXT:-512000}"
PARALLEL="${PARALLEL:-16}"
MTP_DEPTH="${MTP_DEPTH:-3}"
MTP_HEAD_BITS="${MTP_HEAD_BITS:-4}"
POLICY="${POLICY:-kv=nvme,kv_dir=${KV_DIR},placement=vram,mtp_batch_depth=2,dag_overlap=on,auto_continue=on}"

if [[ -z "$SERVER_BIN" || ! -x "$SERVER_BIN" ]]; then
    echo "serve-r9700x2: set SERVER_BIN to executable mistral5-hip-server" >&2
    exit 2
fi
if [[ -z "$KERNELS_DIR" || ! -d "$KERNELS_DIR" ]]; then
    echo "serve-r9700x2: set KERNELS_DIR to directory containing compiled gfx1201 .hsaco files" >&2
    exit 2
fi
if [[ -z "$MODEL_DIR" || ! -d "$MODEL_DIR" ]]; then
    echo "serve-r9700x2: set MODEL_DIR to EXL3-INT8 checkpoint directory" >&2
    exit 2
fi

mkdir -p "$KV_DIR"

SIDECAR_PID=""
SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [[ -n "$SIDECAR_PID" ]] && kill -0 "$SIDECAR_PID" 2>/dev/null; then
        kill "$SIDECAR_PID" 2>/dev/null || true
        wait "$SIDECAR_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ "$START_SIDECAR" == "1" ]]; then
    sidecar_cmd=(
        "$VISION_PYTHON" "$SCRIPT_DIR/vision/pixtral_sidecar.py"
        --model "$MODEL_DIR"
        --host "$VISION_HOST"
        --port "$VISION_PORT"
        --device cpu
        --idle-unload-s 300
    )
    if [[ -n "$VISION_MODEL_DIR" ]]; then
        sidecar_cmd+=(--vision-model "$VISION_MODEL_DIR")
    fi
    "${sidecar_cmd[@]}" &
    SIDECAR_PID=$!
fi

# Pin the two discrete R9700 GPUs and hide any integrated GPU (e.g. 2 GiB gfx1036 iGPU).
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-$DEVICES}"
unset HIP_VISIBLE_DEVICES

server_cmd=(
    "$SERVER_BIN" serve "$MODEL_DIR"
    --kernels "$KERNELS_DIR"
    --host "$HOST"
    --port "$PORT"
    --tp 2
    --devices "$DEVICES"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --vision
    --vision-endpoint "${VISION_HOST}:${VISION_PORT}"
    --mtp-depth "$MTP_DEPTH"
    --mtp-head-bits "$MTP_HEAD_BITS"
    --prompt-cache-disk "$KV_DIR"
    --prompt-cache-gib 15
    --policy "$POLICY"
    --name "$MODEL_NAME"
    --no-update-check
)

if [[ -n "$SIDECAR_PID" ]]; then
    "${server_cmd[@]}" &
    SERVER_PID=$!
    wait "$SERVER_PID"
else
    exec "${server_cmd[@]}"
fi
