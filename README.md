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
**2× AMD Radeon AI PRO R9700** (`gfx1201`, RDNA4, `31.86 GiB` each = `63.72 GiB` VRAM TP2, `300 W / 0 mV` stock cap/card,
PCIe Gen5 x8/x8 P2P `25.17 GB/s` agg) with [TensorFold](https://github.com/ashhart/TensorFold):

- **All-VRAM EXL3-INT8 (recommended for coding work) / MXFP4+Int8W32 (`placement=vram`):** Pins [`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8`](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8) (`3.25bpw`, `39.88 GiB`, oracle Mean KLD `0.007221`, Top-1 `95.31%`) as the default for `./fetch.sh` and `./run.sh`, while also supporting custom `mistral5-exl3-v1` packs (`config/pack.sha256`) and native `IQ8R-MXFP4` checkpoints. Zero host-RAM expert tiering.

> **Quant choice for coding workloads (important):** For multi-session coding work and long-context agents, **use the default `EXL3-INT8` (`3.25bpw`, `~40–44 GiB`) checkpoint**. At `~20–22 GiB`/card for weights, it leaves **`~8.8–10.5 GiB` free VRAM per card**, fitting **3+ concurrent 400K–450K streams purely in GPU VRAM** (`~2.19 GiB` per 400K stream across the 9 Sparse MQA layers) with `1.5–2.3+ GiB` headroom before spilling to Host RAM → NVMe. By contrast, `IQ8R-MXFP4` (`~55 GiB` = `~28.5 GiB`/card, used for the `03e39d5c` peak-throughput receipts below) leaves only `~2.3 GiB`/card for hot VRAM KV (`64K` on Slot 0, `288K` across 16 slots) and spills to Host RAM → NVMe much sooner. Next up: bringing these Wave 15–47 speed gains directly to the EXL3-INT8 `3.25bpw` kernels.
- **Waves 15–47 Roofline RDNA4 WMMA HIP Engine (`03e39d5c`):** Clean 14-patch series in [`engine/patches/`](engine/patches/README.md) on upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `afc940ec` (`tree = d0777b37286c85769a738ca8eba4cfb852c03e3c`), plus the later patches `0015`-`0018` (`tree = 5161aaf7c28d24f029a4e4402e0b92224e91e520`; the receipts below were measured on `0001`-`0014`) (`71` compiled `gfx1201` `.hsaco` objects, `comm=P2P-VRAM`, 2-stream `dag_overlap=on`, single-graph `auto_continue=on`, decoupled `mtp_batch_depth=2` + `--mtp-head-bits 4`, uniform 512K multi-slot NVMe KV + fair scheduler + prefix reuse + `/metrics`, zero AGPL code).
- **Tekken v15 OpenAI tool calling (verified live):** Full OpenAI `tools` schema serialization (`[AVAILABLE_TOOLS]`), streaming/non-streaming `tool_calls` SSE deltas (`[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]`), and multi-turn `tool` result formatting — verified live on 2× R9700 in both Coding-Acceptance Gate A (`tool_calling` single + parallel `2` calls + round-trip PASS) and OpenCode `v2.5.1` (`13/13` structured tool calls, `0` errors).
- **512K (`512,000`-token) 3-tier NVMe KV offload ON by default:** FP8 DSA KV + FP8 Lightning Indexer (`5,280 B/tok` = `2.52 GiB` per full 512K stream), hot VRAM -> Host LRU -> `O_DIRECT` NVMe SSD (`128 GiB` pool) + `15 GiB` host radix prompt cache (`2K..250K` 21/21 OK in BetterBench `0.6.1`).
- **Pixtral 30-layer image/vision ON by default:** Served via CPU-default on-demand [`scripts/vision/pixtral_sidecar.py`](scripts/vision/pixtral_sidecar.py) (`--device cpu`, `dim = 3072`, **`0.00 GiB` steady-state GPU VRAM**; attach `vision.safetensors` from the base checkpoint or pass `VISION_MODEL_DIR`).
- **Verified BetterBench 0.6.1 & Coding-Acceptance Gates (`03e39d5c`):** Full receipts committed in [`results/bb_03e39d5c.json`](results/bb_03e39d5c.json) and [`results/coding-acceptance.json`](results/coding-acceptance.json) (archived earlier `302b4ca0` parity receipts remain in [`results/BETTERBENCH_302b4ca0.md`](results/BETTERBENCH_302b4ca0.md)).

## Quick Start (One Command on Ubuntu + ROCm 2× R9700)

```bash
git clone https://github.com/jayleaton/mistral5-nano-r9700-tensorfold.git
cd mistral5-nano-r9700-tensorfold
./run.sh start
```

`./run.sh start` automatically checks ROCm/2× `gfx1201`, fetches and SHA-256-verifies the pinned Kusuriya `3.25bpw` checkpoint (`~40 GiB` into `$HOME/models`), clones/patches/builds TensorFold HIP + all `71` `.hsaco` kernels (`$HOME/src/tensorfold-mistral5`, requires Zig `0.17.0` and `hipcc`), starts the OpenAI-compatible server on `http://127.0.0.1:8080/v1` with the verified `03e39d5c` flags (`--tp 2 --context 512000 --parallel 16 --mtp-depth 3 --mtp-head-bits 4 --policy kv=nvme,placement=vram,mtp_batch_depth=2,dag_overlap=on,auto_continue=on`), and waits until `/v1/models` is healthy.

```bash
# Manage the running server
./run.sh status
./run.sh logs -f
./run.sh stop

# Enable Pixtral vision (0.00 GiB GPU VRAM) by pointing at a dir with vision.safetensors
VISION_MODEL_DIR="$HOME/models/NemoChonk-Nano-95B-A7B-Preview" ./run.sh start

# Or run the individual steps manually
./fetch.sh "$HOME/models"                  # download & SHA-256 verify 39.88 GiB EXL3-INT8 pack
./setup.sh "$HOME/src/tensorfold-mistral5" # clone TensorFold, apply 18 patches, build binary + 71 .hsaco
./run.sh start --foreground                # or run ./scripts/serve-r9700x2.sh directly
```

Run BetterBench `0.6.1` and the coding-workflow acceptance gates (`Gates A–D`: OpenAI tool calling, multi-chat long-context fairness, hot vs forced-cold NVMe KV parity/latency, and `/metrics` observability) against the running server:

```bash
ENDPOINT=http://127.0.0.1:8080/v1 MODEL_NAME=mistral5-nano OUT_DIR=./bb-out \
  ./bench/run_betterbench.sh

ENDPOINT=http://127.0.0.1:8080/v1 MODEL_NAME=mistral5-nano OUT_DIR=./results \
  make bench-acceptance KIT_DIR=/path/to/tensorfold-recipe-kit
```

> **Prerequisites (Ubuntu x86_64):** ROCm HIP SDK (`hipcc` + `gfx1201` support), Zig `0.17.0` (`./setup.sh` prints the exact one-liner if missing), `git`, `curl`, `python3`, and `~45 GiB` disk space for weights + build. For Pixtral vision, use a Python environment with `torch` and `safetensors` (`VISION_PYTHON=/path/to/python3`).

## Results

Verified `03e39d5c` benchmark and coding-acceptance receipts are committed in [`results/bb_03e39d5c.json`](results/bb_03e39d5c.json) and [`results/coding-acceptance.json`](results/coding-acceptance.json) (archived earlier `302b4ca0` parity report remains in [`results/BETTERBENCH_302b4ca0.md`](results/BETTERBENCH_302b4ca0.md)).

### Verified Release Results (`03e39d5c`, Stock `300 W / 0 mV`, `--vision` ON)

Measured on **2× AMD Radeon AI PRO R9700** (`gfx1201`, stock `300 W / 0 mV`, PCIe Gen5 x8/x8, `comm=P2P-VRAM`, `0.00 GiB` Vision VRAM) with `--tp 2 --context 512000 --parallel 16 --mtp-depth 3 --mtp-head-bits 4 --policy kv=nvme,placement=vram,mtp_batch_depth=2,dag_overlap=on,auto_continue=on` and `--vision` ON. `% of roof` is measured throughput against the verified 2× R9700 silicon ceiling ([`hardware/receipts/roofline-r9700x1.json`](hardware/receipts/roofline-r9700x1.json) scaled 2×; see [`docs/GAP.md`](docs/GAP.md)).

| Benchmark (`T=0.7`, cold nonce, `--vision` ON) | TensorFold HIP TP2 (`03e39d5c`) | Silicon Roof (`2× R9700`) | % of roof | Receipt |
|---|---:|---:|---:|---|
| **TTFT p50 (raw / BetterBench 0.6.1)** | **`33.5–33.8 ms`** raw / **`61 ms`** BB | — | — | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| **BB 0.6.1 `B=1` Combined Decode (`5×8` cat = 40/40 OK)** | **`234.5 tok/s`** (1%-low ITL `90.1 t/s` = `11.1 ms`) | `413.3–507.2 tok/s` | `46.2–56.7%` | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| — `code` / `chat` (5 passes each) | **`240.3`** / **`215.3 tok/s`** | `507.2` / `413.3 tok/s` | `47.4%` / `52.1%` | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| — `summarization` / `file_edit` / `math` / `json` | **`259.0`** / **`257.9`** / **`252.4`** / **`252.2 tok/s`** | `507.2 tok/s` | `49.7–51.1%` | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| — `reasoning` / `prose` (5 passes each) | **`223.0`** / **`188.6 tok/s`** | `413.3 tok/s` | `54.0%` / `45.6%` | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| **BB 0.6.1 Prefill `2K` / `8K` / `16K` / `32K`** | **`9,150.6`** / **`11,338.6`** / **`11,963.0`** / **`11,984.1 tok/s`** | `52,013` (`8K`) / `51,657` (`32K`) | `21.8%` / `23.2%` | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| **BB 0.6.1 Prefill `64K` (`47,497` tok; hot `12,053.0`)** | **`11,852.0 tok/s`** BB (`12,053.0` hot) | `51,100 tok/s` | `23.2%` (`23.6%` hot) | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| **BB 0.6.1 Prefill `128K` / `250K` (NVMe KV, `21/21` OK)** | **`3,127.2`** / **`1,500.7 tok/s`** | `50,281` / `48,700 tok/s` | `6.2%` / `3.1%` | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| **BB 0.6.1 Concurrency `x1 / x2 / x4 / x8 / x16` (`16/16` OK)** | **`231.0 / 335.9 / 415.7 / 584.3 / 654.5 tok/s`** | `1,445 tok/s` (`x16` plain) | `45.3%` (`x16`) | [bb_03e39d5c.json](results/bb_03e39d5c.json) |
| — `x8` / `x16` per-request & TTFT | **`88.4`/req** (`136.4 / 137.6 ms`) · **`66.3`/req** (`269.3 / 270.1 ms`) | — | — | [bb_03e39d5c.json](results/bb_03e39d5c.json) |

### End-to-End Feature Verification (`03e39d5c`)

- **Live Pixtral Vision (`--vision` ON, CPU sidecar, `0.00 GiB` GPU VRAM):** `64×64` solid red PNG -> `'Red'`.
- **Full `2K..250K` Prefill Sweep (`21/21` OK):** All 7 depths from `2K` through `250K` (`185.6K` prompt tokens) completed cleanly with `kv=nvme` (`11,852.0 tok/s` at `64K`, `3,127.2 tok/s` at `128K`, `1,500.7 tok/s` at `250K`).
- **Live Coding-Workflow Acceptance Gates A–D (`03e39d5c`, [`results/coding-acceptance.json`](results/coding-acceptance.json)):** **4/4 PASS** (`verdict=PASS`, `mock=false`, total **`14.1 s`**):
  - **Gate A (`tool_calling`, `1.45 s`):** Single + parallel (`2`) OpenAI tool calls + `role=tool` round-trip PASS.
  - **Gate B (`multi_chat`, `6.42 s`):** `2/2` concurrent `20.4K`-token slots recalled exact needles (`66.81` & `160.41 tok/s`), interleaved decode **`75.68 tok/s`** (`ttft=2.13 s`), disconnect recovery OK.
  - **Gate C (`nvme_kv`, `6.21 s`):** Hot **`12,143.6 tok/s`** prefill / **`192.8 tok/s`** decode and forced-cold tiered **`12,202.9 tok/s`** prefill / **`181.0 tok/s`** decode both recalled needles cleanly.
  - **Gate D (`observability`, `0.001 s`):** `/health`, `/v1/models`, and `6` `tensorfold:` Prometheus series on `/metrics` PASS.

### Signed Kit Receipts

Signed `recipe bench` / `recipe gate` / `recipe soak` receipts (`recipe results results/ --write README.md`) populate the block below when captured through the `recipe` CLI:

<!-- recipe:results:start -->
_No signed `recipe` CLI receipts yet — see verified `03e39d5c` BetterBench 0.6.1 and coding-acceptance receipts in [`results/bb_03e39d5c.json`](results/bb_03e39d5c.json) and [`results/coding-acceptance.json`](results/coding-acceptance.json) above._
<!-- recipe:results:end -->

## Repository Layout

- [run.sh](run.sh), [fetch.sh](fetch.sh), [setup.sh](setup.sh) — One-command lifecycle CLI (`start`/`stop`/`status`/`logs`/`check`), SHA-256 checkpoint fetcher, and TensorFold HIP `gfx1201` patch+build script (`18` patches, `71` `.hsaco` objects).
- [scripts/serve-r9700x2.sh](scripts/serve-r9700x2.sh) — Foreground 2× R9700 launcher wiring all verified `03e39d5c` flags and `ROCR_VISIBLE_DEVICES=0,1`.
- [engine/patches/](engine/patches/README.md) — Clean 18-patch `git format-patch` series: `0001`-`0014` (`afc940ec..03e39d5c`, tree `d0777b37286c85769a738ca8eba4cfb852c03e3c`) and the later patches `0015`-`0018`; `git am` replay-verified to exact tree `5161aaf7c28d24f029a4e4402e0b92224e91e520`.
- [hardware/r9700x2.toml](hardware/r9700x2.toml) — 2× AMD Radeon AI PRO R9700 (`gfx1201`, 300 W/card, `ROCR_VISIBLE_DEVICES=0,1`, TP2 P2P, NVMe pool) referencing verified [hardware/receipts/roofline-r9700x1.json](hardware/receipts/roofline-r9700x1.json).
- [recipes/r9700-x2/recipe.toml](recipes/r9700-x2/recipe.toml) — Schema-2 recipe pinning upstream `afc940ec` + 18-patch series (`03e39d5c` + `0015`-`0018`, tree `5161aaf7`), `tp = 2`, `context = 512000`, `parallel = 16`, `vision = true`, `--vision-endpoint 127.0.0.1:18950`, `--mtp-depth 3`, `--mtp-head-bits 4`, and `TF_POLICY`.
- [scripts/vision/pixtral_sidecar.py](scripts/vision/pixtral_sidecar.py) — Apache-2.0 CPU-default on-demand Pixtral 30-layer vision encoder sidecar (`dim = 3072`, `0.00 GiB` steady-state GPU VRAM).
- [bench/bb-config.json](bench/bb-config.json), [bench/run_betterbench.sh](bench/run_betterbench.sh), [bench/merge_betterbench.py](bench/merge_betterbench.py), [bench/run_coding_acceptance.sh](bench/run_coding_acceptance.sh) — Two-phase BetterBench `0.6.1` runner (`--decode --prefill` + `--concurrency` + JSON merge) and Gates A–D coding acceptance runner at `512,000` context.
- [results/bb_03e39d5c.json](results/bb_03e39d5c.json), [results/coding-acceptance.json](results/coding-acceptance.json), [results/BETTERBENCH_302b4ca0.md](results/BETTERBENCH_302b4ca0.md) — Verified `03e39d5c` BetterBench `0.6.1` and Gates A–D coding-acceptance receipts, plus archived `302b4ca0` baseline receipts.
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
