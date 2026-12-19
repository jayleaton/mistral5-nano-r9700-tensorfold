# Mistral 5 Nano 95B-A7B on 2× AMD R9700 (`gfx1201`) — TensorFold HIP

Standalone `tensorfold-recipe-kit` (schema 2) recipe repository for serving
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano Preview, 95.2B text+MTP / 100.16B total including Pixtral vision, 5.95B active GEMM parameters) on **2× AMD Radeon AI PRO R9700** (`gfx1201`, RDNA4, `31.86 GiB` each = `63.72 GiB` VRAM TP2, `300 W` stock cap/card, PCIe Gen5 x8/x8 P2P `25.17 GB/s` agg):

- **All-VRAM EXL3-INT8 quant (`39.88 GiB` verified / `<= 44.5 GiB` custom):** Pins [`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8`](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8) (`3.25bpw`, `39.88 GiB`, oracle Mean KLD `0.007221`, Top-1 `95.31%`, `28.60 GiB / 31.86 GiB` steady VRAM per rank) while remaining compatible with custom `mistral5-exl3-v1` packs (`config/pack.sha256`). Zero host-RAM expert tiering.
- **Direct VRAM P2P AllReduce + RDNA4 WMMA HIP Engine (`302b4ca0`):** 8-patch series in [`engine/patches/`](engine/patches/README.md) on upstream `ashhart/TensorFold` `afc940ec` (`tree = 3596cedef8c1e9930e96c0359dbc5a24cc56109d`, `29` compiled `gfx1201` `.hsaco` objects, `comm=P2P-VRAM`, static HIP graphs for single-stream MTP3 and batched decode/MTP, `17/17` host test suites, `pr_check.py` 0 errors).
- **Production default flags (ALL ON simultaneously):** `--tp 2 --devices 0,1 --context 512000 --parallel 16 --vision --vision-endpoint 127.0.0.1:18950 --prompt-cache-disk prompt-cache --prompt-cache-gib 15 --mtp-depth 3 --mtp-shortlist 49152` with `ROCR_VISIBLE_DEVICES=0,1` and `TF_POLICY="exl3_int8=on,kv=nvme,kv_host_mib=1536,kv_hot_blocks=2048,graphs=on,shm_ar=on"`.
- **500K (`512,000`-token) 3-tier NVMe KV offload ON by default:** FP8 DSA KV + FP8 Lightning Indexer (`5,280 B/tok` = `2.52 GiB` per full 512K stream), `kv_hot_blocks=2048` (`131,072` hot VRAM tokens) -> `1,536 MiB` Host LRU -> `O_DIRECT` NVMe SSD (`128 GiB` pool) + `15 GiB` host radix prompt cache.
- **Pixtral 30-layer image/vision ON by default:** Served via CPU-default on-demand [`scripts/vision/pixtral_sidecar.py`](scripts/vision/pixtral_sidecar.py) (`--device cpu`, `dim = 3072`, **`0.00 GiB` steady-state GPU VRAM**; supports embedded `vision.safetensors` or `--vision-model` fallback).
- **Canonical BetterBench 0.6.1 parity:** Full publishable [`bench/bb-config.json`](bench/bb-config.json) (`20` passes/category, `3` warmup, `T=0.7`, cold nonce, `48` concurrency requests across `[1, 2, 4, 8, 16]`, `8` prefill runs / `2` warmup).

## Results

Full verbatim BetterBench 0.6.1 report and JSON/HTML artifacts are committed in [`results/BETTERBENCH_302b4ca0.md`](results/BETTERBENCH_302b4ca0.md).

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

### Signed Kit Receipts

Signed `recipe bench` / `recipe gate` / `recipe soak` receipts (`recipe results results/ --write README.md`) populate the block below when captured through the `recipe` CLI:

<!-- recipe:results:start -->
_No signed `recipe` CLI receipts yet — see verified canonical BetterBench 0.6.1 receipts in [`results/BETTERBENCH_302b4ca0.md`](results/BETTERBENCH_302b4ca0.md) above._
<!-- recipe:results:end -->

## Quick Start (2× AMD R9700)

```sh
# 1. Launch Pixtral CPU vision sidecar (0.00 GiB GPU VRAM) + TensorFold HIP TP2 server
#    (starts sidecar automatically when START_SIDECAR=1; set START_SIDECAR=0 to manage it separately)
SERVER_BIN=/path/to/TensorFold/zig-out/bin/mistral5-hip-server \
KERNELS_DIR=/path/to/TensorFold/zig-out/kernels \
MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8 \
  ./scripts/serve-r9700x2.sh

# 2. Run canonical BetterBench 0.6.1 suite
ENDPOINT=http://127.0.0.1:8080/v1 MODEL_NAME=mistral5-nano OUT_DIR=./bb-out \
  ./bench/run_betterbench.sh
```

## Repository Layout

- [hardware/r9700x2.toml](hardware/r9700x2.toml) — 2× AMD Radeon AI PRO R9700 (`gfx1201`, 300 W/card, `ROCR_VISIBLE_DEVICES=0,1`, TP2 P2P, NVMe pool) referencing verified [hardware/receipts/roofline-r9700x1.json](hardware/receipts/roofline-r9700x1.json).
- [recipes/r9700-x2/recipe.toml](recipes/r9700-x2/recipe.toml) — Schema-2 recipe pinning upstream `afc940ec` + 8-patch series (`302b4ca0`, tree `3596cede`), `tp = 2`, `context = 512000`, `vision = true`, `--vision-endpoint 127.0.0.1:18950`, `--mtp-depth 3`, `--mtp-shortlist 49152`, and `TF_POLICY`.
- [engine/patches/](engine/patches/README.md) — Clean 8-patch `git format-patch` series (`afc940ec..302b4ca0`, `git am` replay-verified to exact tree `3596cedef8c1e9930e96c0359dbc5a24cc56109d`).
- [scripts/serve-r9700x2.sh](scripts/serve-r9700x2.sh) — Canonical 2× R9700 launch script wiring all verified `302b4ca0` flags and `ROCR_VISIBLE_DEVICES=0,1`.
- [scripts/vision/pixtral_sidecar.py](scripts/vision/pixtral_sidecar.py) — Apache-2.0 CPU-default on-demand Pixtral 30-layer vision encoder sidecar (`dim = 3072`, `0.00 GiB` steady-state GPU VRAM).
- [bench/bb-config.json](bench/bb-config.json), [bench/run_betterbench.sh](bench/run_betterbench.sh), [bench/merge_betterbench.py](bench/merge_betterbench.py) — Two-phase BetterBench 0.6.1 runner (`--decode --prefill` + `--concurrency` + JSON merge) at `512,000` context.
- [results/BETTERBENCH_302b4ca0.md](results/BETTERBENCH_302b4ca0.md) — Verbatim BetterBench 0.6.1 parity report with JSON and HTML receipts (`bb_302b4ca0_{decode,prefill,conc}.{json,html}`).
- [scripts/check-public.sh](scripts/check-public.sh), [scripts/check_secrets.py](scripts/check_secrets.py), [scripts/safe_exec.py](scripts/safe_exec.py) — Public hygiene and secret scanner.
- [docs/FIELD.md](docs/FIELD.md), [docs/GAP.md](docs/GAP.md), [docs/METHOD.md](docs/METHOD.md), [docs/VISION.md](docs/VISION.md), [docs/LICENSING.md](docs/LICENSING.md), [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md) — Field scan, measured-roof gap analysis, quantization methodology, vision protocol, licensing, and known issues.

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
