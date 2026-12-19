<p align="center">
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&logoColor=white" alt="Follow @jayleaton"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee: Support"></a>
</p>

Follow me on X for more updates: https://x.com/jayleaton  
Support my work here: https://buymeacoffee.com/jayleaton

# Mistral 5 Nano 95B-A7B on 2× AMD R9700 (`gfx1201`) — TensorFold HIP

Reproducible, self-contained recipe for serving
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano Preview, 95.2B text+MTP / 100.16B total including Pixtral vision, 5.95B active GEMM parameters) on
**2× AMD Radeon AI PRO R9700** (`gfx1201`, RDNA4, `31.86 GiB` each = `63.72 GiB` VRAM TP2, `300 W` stock cap/card,
PCIe Gen5 x8/x8 P2P `25.17 GB/s` agg) with [TensorFold](https://github.com/ashhart/TensorFold):

- **All-VRAM EXL3-INT8 quant (`39.88 GiB` verified / `<= 44.5 GiB` custom):** Pins [`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8`](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8) (`3.25bpw`, `39.88 GiB`, oracle Mean KLD `0.007221`, Top-1 `95.31%`, `28.60 GiB / 31.86 GiB` steady VRAM per rank) while remaining compatible with custom `mistral5-exl3-v1` packs (`config/pack.sha256`). Zero host-RAM expert tiering.
- **Direct VRAM P2P AllReduce + RDNA4 WMMA HIP Engine (`50cf5847`, Wave 14A–14C + Tekken v15 Tool Calling + Uniform 512K Multi-Slot):** Clean 13-patch series in [`engine/patches/`](engine/patches/README.md) on upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `afc940ec` (`tree = 9a5649d0464a9ce024360cd9fc32c74ec8735375`, `33` compiled `gfx1201` `.hsaco` objects, `comm=P2P-VRAM`, static HIP graphs for single-stream MTP3 and batched decode/MTP, uniform 512K multi-slot NVMe KV + fair scheduler + prefix reuse + `/metrics`, `pr_check.py` 0 errors, zero AGPL code).
- **Tekken v15 OpenAI tool calling (verified live with OpenCode `v2.5.1`):** Full OpenAI `tools` schema serialization (`[AVAILABLE_TOOLS]`), streaming/non-streaming `tool_calls` SSE deltas (`[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]`), and multi-turn `tool` result formatting — verified live on 2× R9700 with OpenCode `v2.5.1` (`13/13` structured tool calls including parallel calls, streaming `[THINK]` reasoning, and multi-turn file read/edit/unittest loops with `0` errors).
- **512K (`512,000`-token) 3-tier NVMe KV offload ON by default:** FP8 DSA KV + FP8 Lightning Indexer (`5,280 B/tok` = `2.52 GiB` per full 512K stream), `kv_hot_blocks=2048` (`131,072` hot VRAM tokens) -> `1,536 MiB` Host LRU -> `O_DIRECT` NVMe SSD (`128 GiB` pool) + `15 GiB` host radix prompt cache.
- **Pixtral 30-layer image/vision ON by default:** Served via CPU-default on-demand [`scripts/vision/pixtral_sidecar.py`](scripts/vision/pixtral_sidecar.py) (`--device cpu`, `dim = 3072`, **`0.00 GiB` steady-state GPU VRAM**; attach `vision.safetensors` from the base checkpoint or pass `VISION_MODEL_DIR`).
- **Canonical BetterBench 0.6.1 parity:** Full publishable [`bench/bb-config.json`](bench/bb-config.json) (`20` passes/category, `3` warmup, `T=0.7`, cold nonce, `48` concurrency requests across `[1, 2, 4, 8, 16]`, `8` prefill runs / `2` warmup).

## Quick Start (One Command on Ubuntu + ROCm 2× R9700)

```bash
git clone https://github.com/jayleaton/mistral5-nano-r9700-tensorfold.git
cd mistral5-nano-r9700-tensorfold
./run.sh start
```

`./run.sh start` automatically checks ROCm/2× `gfx1201`, fetches and SHA-256-verifies the pinned Kusuriya `3.25bpw` checkpoint (`~40 GiB` into `$HOME/models`), clones/patches/builds TensorFold HIP + all `33` `.hsaco` kernels (`$HOME/src/tensorfold-mistral5`, requires Zig `0.17.0` and `hipcc`), starts the OpenAI-compatible server on `http://127.0.0.1:8080/v1`, and waits until `/v1/models` is healthy.

```bash
# Manage the running server
./run.sh status
./run.sh logs -f
./run.sh stop

# Enable Pixtral vision (0.00 GiB GPU VRAM) by pointing at a dir with vision.safetensors
VISION_MODEL_DIR="$HOME/models/NemoChonk-Nano-95B-A7B-Preview" ./run.sh start

# Or run the individual steps manually
./fetch.sh "$HOME/models"                  # download & SHA-256 verify 39.88 GiB EXL3-INT8 pack
./setup.sh "$HOME/src/tensorfold-mistral5" # clone TensorFold, apply 13 patches, build binary + 33 .hsaco
./run.sh start --foreground                # or run ./scripts/serve-r9700x2.sh directly
```

Run canonical BetterBench `0.6.1` and the coding-workflow acceptance gates (`Gates A–D`: OpenAI tool calling, multi-chat long-context fairness, hot vs forced-cold NVMe KV parity/latency, and `/metrics` observability) against the running server:

```bash
ENDPOINT=http://127.0.0.1:8080/v1 MODEL_NAME=mistral5-nano OUT_DIR=./bb-out \
  ./bench/run_betterbench.sh

ENDPOINT=http://127.0.0.1:8080/v1 MODEL_NAME=mistral5-nano OUT_DIR=./results \
  make bench-acceptance KIT_DIR=/path/to/tensorfold-recipe-kit
```

> **Prerequisites (Ubuntu x86_64):** ROCm HIP SDK (`hipcc` + `gfx1201` support), Zig `0.17.0` (`./setup.sh` prints the exact one-liner if missing), `git`, `curl`, `python3`, and `~45 GiB` disk space for weights + build. For Pixtral vision, use a Python environment with `torch` and `safetensors` (`VISION_PYTHON=/path/to/python3`).

## Results

Full verbatim BetterBench `0.6.1` report and JSON/HTML artifacts are committed in [`results/BETTERBENCH_302b4ca0.md`](results/BETTERBENCH_302b4ca0.md).

### Verified Canonical BetterBench 0.6.1 Parity (`302b4ca0`, All Features ON)

Measured on **2× AMD Radeon AI PRO R9700** (`gfx1201`, `300 W` stock, PCIe Gen5 x8/x8, `comm=P2P-VRAM`, `28.60 GiB / 31.86 GiB` VRAM per rank, `0.00 GiB` Vision VRAM) with `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`), `--context 512000`, `kv=nvme`, `--vision-endpoint 127.0.0.1:18950`, `--mtp-depth 3`, `--mtp-shortlist 49152`. `% of roof` is measured throughput against the verified 2× R9700 silicon ceiling ([`hardware/receipts/roofline-r9700x1.json`](hardware/receipts/roofline-r9700x1.json) scaled 2×; see [`docs/GAP.md`](docs/GAP.md)).

| Benchmark (`bench/bb-config.json`, `T=0.7`, cold nonce) | TensorFold HIP TP2 (`302b4ca0`) | Silicon Roof (`2× R9700`) | % of roof | Receipt |
|---|---:|---:|---:|---|
| **Plain Decode (`--no-mtp`, greedy code)** | **`102.7 tok/s`** | `289.8 tok/s` | `35.4%` | [BETTERBENCH_302b4ca0.md](results/BETTERBENCH_302b4ca0.md) |
| **BB 0.6.1 Decode Combined (8 cats × 20 passes = 160 runs)** | **`152.3 tok/s`** (TTFT `75.0 ms`, ITL 1%-low `58.9`) | `413.3–507.2 tok/s` | `30.0–36.8%` | [bb_302b4ca0_decode.json](results/bb_302b4ca0_decode.json) |
| — `code` / `chat` (20 passes each) | **`155.1`** / **`139.6 tok/s`** | `507.2` / `413.3 tok/s` | `30.6%` / `33.8%` | [bb_302b4ca0_decode.json](results/bb_302b4ca0_decode.json) |
| — `json` / `file_edit` / `math` / `summarization` | **`174.9`** / **`172.7`** / **`169.5`** / **`164.9 tok/s`** | `507.2 tok/s` | `32.5–34.5%` | [bb_302b4ca0_decode.json](results/bb_302b4ca0_decode.json) |
| — `reasoning` / `prose` (20 passes each) | **`135.9`** / **`124.0 tok/s`** | `413.3 tok/s` | `32.9%` / `30.0%` | [bb_302b4ca0_decode.json](results/bb_302b4ca0_decode.json) |
| **BB 0.6.1 Prefill `2K` / `8K` / `16K` (8 runs each)** | **`5,930.8`** / **`6,227.4`** / **`6,147.2 tok/s`** | `52,013 tok/s` (`8K`) | `12.0%` (`8K`) | [bb_302b4ca0_prefill.json](results/bb_302b4ca0_prefill.json) |
| **BB 0.6.1 Prefill `32K` / `64K` / `128K` (8 runs each)** | **`6,098.6`** / **`6,031.8`** (p99 `6,100.1`) / **`5,951.0 tok/s`** | `51,657` / `50,281 tok/s` | `11.8%` (`32K`/`128K`) | [bb_302b4ca0_prefill.json](results/bb_302b4ca0_prefill.json) |
| **BB 0.6.1 Concurrency `x1 / x2 / x4 / x8 / x16` (`240/240` OK)** | **`146.0 / 215.5 / 274.3 / 368.7 / 406.4 tok/s`** | `1,445 tok/s` (`x16` plain) | `28.1%` (`x16`) | [bb_302b4ca0_conc.json](results/bb_302b4ca0_conc.json) |

### End-to-End Feature Verification (`302b4ca0`)

- **Greedy Math (`17 * 23`):** `exact391=True` (`pt=17, ct=32, wall=0.266s`).
- **Live Pixtral Vision (`--vision-endpoint 127.0.0.1:18950`, CPU sidecar, `0.00 GiB` GPU VRAM):** `64×64` solid red PNG -> `red=True` (`pt=27, ct=31, wall=0.234s`).
- **16K Needle (Hot VRAM):** `pt=17445, ttft=2.754s (6,334.4 tok/s), needle=True` (`COBALT-7741-PHOENIX`).
- **3-Tier 512K NVMe KV Spill + Reload + Exact Needle Recall:** Forced `>9K` tokens through Host LRU -> `O_DIRECT` NVMe disk (`87 MiB` written to `tf_ml5_kv_*_0.bin`), reloaded and recalled exact needle (`needle=True`).
- **OpenCode `v2.5.1` Agentic Tool Calling (`02a0325e` / Tekken v15 tool fix):** `13/13` structured OpenAI tool calls completed (`read`, `glob`, `write`, `edit`, `shell` — including parallel tool calls, streaming `[THINK]` reasoning, and multi-turn edits up to `15.8K` input tokens, `14/14` generated `unittest` cases passing, `0` malformed tool calls or HTTP errors).
- **Live Coding-Workflow Acceptance Gates A–D (`50cf5847`, [`results/coding-acceptance.json`](results/coding-acceptance.json)):** `verdict=PASS` (`mock=false`) across all 4 gates: Gate A (`tool_calling`: single + parallel `2` calls + `role=tool` round-trip OK), Gate B (`multi_chat`: `2/2` concurrent `20.4K`-token slots recalled needles, interleaved decode `15.29 tok/s`, disconnect recovery OK), Gate C (`nvme_kv`: hot `5,692 tok/s` prefill & forced-cold tiered `3,515 tok/s` prefill / `15.07 tok/s` decode both recalled needle cleanly), Gate D (`observability`: `/health`, `/v1/models`, and `6` `tensorfold:` Prometheus series on `/metrics`).

### Signed Kit Receipts

Signed `recipe bench` / `recipe gate` / `recipe soak` receipts (`recipe results results/ --write README.md`) populate the block below when captured through the `recipe` CLI:

<!-- recipe:results:start -->
_No signed `recipe` CLI receipts yet — see verified canonical BetterBench 0.6.1 receipts in [`results/BETTERBENCH_302b4ca0.md`](results/BETTERBENCH_302b4ca0.md) above._
<!-- recipe:results:end -->

## Repository Layout

- [run.sh](run.sh), [fetch.sh](fetch.sh), [setup.sh](setup.sh) — One-command lifecycle CLI (`start`/`stop`/`status`/`logs`/`check`), SHA-256 checkpoint fetcher, and TensorFold HIP `gfx1201` patch+build script.
- [scripts/serve-r9700x2.sh](scripts/serve-r9700x2.sh) — Foreground 2× R9700 launcher wiring all verified `302b4ca0` flags and `ROCR_VISIBLE_DEVICES=0,1`.
- [engine/patches/](engine/patches/README.md) — Clean 13-patch `git format-patch` series (`afc940ec..50cf5847`, `git am` replay-verified to exact tree `9a5649d0464a9ce024360cd9fc32c74ec8735375`).
- [hardware/r9700x2.toml](hardware/r9700x2.toml) — 2× AMD Radeon AI PRO R9700 (`gfx1201`, 300 W/card, `ROCR_VISIBLE_DEVICES=0,1`, TP2 P2P, NVMe pool) referencing verified [hardware/receipts/roofline-r9700x1.json](hardware/receipts/roofline-r9700x1.json).
- [recipes/r9700-x2/recipe.toml](recipes/r9700-x2/recipe.toml) — Schema-2 recipe pinning upstream `afc940ec` + 13-patch series (`50cf5847`, tree `9a5649d0`), `tp = 2`, `context = 512000`, `vision = true`, `--vision-endpoint 127.0.0.1:18950`, `--mtp-depth 3`, `--mtp-shortlist 49152`, and `TF_POLICY`.
- [scripts/vision/pixtral_sidecar.py](scripts/vision/pixtral_sidecar.py) — Apache-2.0 CPU-default on-demand Pixtral 30-layer vision encoder sidecar (`dim = 3072`, `0.00 GiB` steady-state GPU VRAM).
- [bench/bb-config.json](bench/bb-config.json), [bench/run_betterbench.sh](bench/run_betterbench.sh), [bench/merge_betterbench.py](bench/merge_betterbench.py), [bench/run_coding_acceptance.sh](bench/run_coding_acceptance.sh) — Two-phase BetterBench `0.6.1` runner (`--decode --prefill` + `--concurrency` + JSON merge) and Gates A–D coding acceptance runner at `512,000` context.
- [results/BETTERBENCH_302b4ca0.md](results/BETTERBENCH_302b4ca0.md), [results/coding-acceptance.json](results/coding-acceptance.json) — Verbatim BetterBench `0.6.1` parity report (`bb_302b4ca0_{decode,prefill,conc}.{json,html}`) and live passing Gates A–D acceptance receipt (`50cf5847`).
- [docs/FIELD.md](docs/FIELD.md), [docs/GAP.md](docs/GAP.md), [docs/METHOD.md](docs/METHOD.md), [docs/VISION.md](docs/VISION.md), [docs/LICENSING.md](docs/LICENSING.md), [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md) — Field scan, measured-roof gap analysis, quantization methodology, vision protocol, licensing, and known issues.

## Links & Related Recipes

- **Engine:** [ashhart/TensorFold](https://github.com/ashhart/TensorFold)
- **Base Model:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- **Quantized Pack (`3.25bpw` EXL3-INT8):** [kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8)
- **Other TensorFold Recipes:** [jayleaton/qwen4-35b-a3b-tensorfold](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold) · [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
- **Updates & Support:** [X (@jayleaton)](https://x.com/jayleaton) · [Buy Me a Coffee](https://buymeacoffee.com/jayleaton)

## Quick Verification (CPU-Only)

```sh
# 1. Public hygiene & secrets check
./scripts/check-public.sh

# 2. Full CPU verification suite (lint, shellcheck, pytest, kit checks)
make check-full KIT_DIR=/path/to/tensorfold-recipe-kit
```

## Licensing

- Code, recipes, scripts, and documentation: **Apache-2.0** ([LICENSE](LICENSE)).
- Model weights: **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`; [MODEL_LICENSE.md](MODEL_LICENSE.md)).
- Third-party attributions: [NOTICE](NOTICE) and [docs/LICENSING.md](docs/LICENSING.md).
- Zero `AGPL-3.0-only` code.
