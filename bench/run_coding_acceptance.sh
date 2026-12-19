#!/usr/bin/env bash
# Coding-workflow & multi-chat 512K acceptance harness (Gates A-D) alongside BetterBench 0.6.1.
#
# Runs tensorfold_testkit.coding_acceptance against the live 2x R9700 server (or MOCK=1)
# and writes results/coding-acceptance.json right alongside BetterBench JSON receipts:
#   Gate A: Streaming OpenAI tool calling, delta.tool_calls JSON validity, parallel calls, role=tool round-trip
#   Gate B: Uniform multi-slot long-context needle recall, interleaved decode fairness, disconnect recovery
#   Gate C: Hot VRAM vs forced-cold tiered NVMe KV parity and prefill/decode throughput floors
#   Gate D: /health, /v1/models, and /metrics (tensorfold: Prometheus prefix) observability
#
# Environment overrides:
#   ENDPOINT               Server base URL (default: http://127.0.0.1:8080/v1)
#   COLD_ENDPOINT          Optional forced-cold NVMe server URL for Gate C
#   MODEL_NAME             Served model name (default: mistral5-nano)
#   OUT_DIR                Output directory for coding-acceptance.json (default: results)
#   SESSIONS               Concurrent long-context sessions for Gate B (default: 2)
#   PROMPT_TOKENS          Target prompt tokens per long session (default: 16384)
#   SPILL_SESSIONS         Eviction filler sessions for Gate C (default: 2)
#   SPILL_TOKENS           Filler tokens per eviction pass in Gate C (default: 8192)
#   MAX_TOKENS             Max completion tokens per probe (default: 512)
#   MIN_DECODE_TPS         Gate B interleaved decode tok/s floor (default: 10.0)
#   MIN_TIERED_DECODE_TPS  Gate C tiered decode tok/s floor (default: 15.0)
#   MIN_TIERED_PREFILL_TPS Gate C tiered prefill tok/s floor (default: 100.0)
#   RUN_OPENCODE           Set to 1 to also run optional opencode CLI agentic probe (default: 0)
#   MOCK                   Set to 1 to run against the local stand-in server (default: 0)
set -euo pipefail

ENDPOINT="${ENDPOINT:-http://127.0.0.1:8080/v1}"
COLD_ENDPOINT="${COLD_ENDPOINT:-}"
MODEL_NAME="${MODEL_NAME:-mistral5-nano}"
OUT_DIR="${OUT_DIR:-results}"
SESSIONS="${SESSIONS:-2}"
PROMPT_TOKENS="${PROMPT_TOKENS:-16384}"
SPILL_SESSIONS="${SPILL_SESSIONS:-2}"
SPILL_TOKENS="${SPILL_TOKENS:-8192}"
MAX_TOKENS="${MAX_TOKENS:-512}"
MIN_DECODE_TPS="${MIN_DECODE_TPS:-10.0}"
MIN_TIERED_DECODE_TPS="${MIN_TIERED_DECODE_TPS:-15.0}"
MIN_TIERED_PREFILL_TPS="${MIN_TIERED_PREFILL_TPS:-100.0}"
RUN_OPENCODE="${RUN_OPENCODE:-0}"
MOCK="${MOCK:-0}"

mkdir -p "$OUT_DIR"
OUT_JSON="$OUT_DIR/coding-acceptance.json"

cmd=(
  python3 -m tensorfold_testkit coding-acceptance
  --model "$MODEL_NAME"
  --sessions "$SESSIONS"
  --prompt-tokens "$PROMPT_TOKENS"
  --spill-sessions "$SPILL_SESSIONS"
  --spill-tokens "$SPILL_TOKENS"
  --max-tokens "$MAX_TOKENS"
  --min-decode-tps "$MIN_DECODE_TPS"
  --min-tiered-decode-tps "$MIN_TIERED_DECODE_TPS"
  --min-tiered-prefill-tps "$MIN_TIERED_PREFILL_TPS"
  --out "$OUT_JSON"
)

if [ "$MOCK" = "1" ]; then
  cmd+=(--mock)
else
  cmd+=(--url "$ENDPOINT")
  if [ -n "$COLD_ENDPOINT" ]; then
    cmd+=(--cold-url "$COLD_ENDPOINT")
  fi
fi

if [ "$RUN_OPENCODE" = "1" ]; then
  cmd+=(--opencode)
fi

"${cmd[@]}"
echo "run_coding_acceptance: wrote $OUT_JSON"
