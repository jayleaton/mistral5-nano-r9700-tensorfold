# Mistral 5 Nano 95B-A7B on 2× AMD R9700 (`gfx1201`) — TensorFold HIP

Standalone `tensorfold-recipe-kit` (schema 2) recipe repository for serving
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano Preview, 95.2B text+MTP / 100.16B total including Pixtral vision, 5.95B active GEMM parameters) on **2× AMD Radeon AI PRO R9700** (`gfx1201`, RDNA4, `31.86 GiB` each = `63.72 GiB` VRAM TP2, `300 W` stock cap/card):

- **All-VRAM EXL3-INT8 quant (`~40.0–42.7 GiB`):** Keeps 100% of text + MTP3 weights resident in 2× R9700 VRAM (`~20.0–21.4 GiB/card`, `~21–24 GiB` headroom, zero host-RAM expert tiering).
- **500K (`512,000`-token) context + NVMe KV offload ON by default:** FP8 DSA KV + FP8 Lightning Indexer (`5,280 B/tok` = `2.52 GiB` per full 512K stream), backed by `kv=nvme` (`--prompt-cache-disk prompt-cache`, `16 GiB` RAM L2 + `128 GiB` NVMe pool).
- **Pixtral 30-layer image/vision ON by default:** Served via CPU-default on-demand `scripts/vision/pixtral_sidecar.py` (`--device cpu`, `dim = 3072`, `0 GiB` steady-state GPU VRAM).
- **Native 3-token MTP speculation:** Built-in 1-layer MoE+DSA MTP (`--mtp-depth 3`) with frequency-ranked shortlist / quantized draft `lm_head`.

> **Status:** Scaffolding, schema-2 manifest, `hardware/r9700x2.toml` (with verified single-R9700 `gfx1201` roofline receipt), Nano Pixtral vision sidecar, BetterBench 0.6.1 runner, public hygiene checks, and CPU unit tests are complete. Live 2× R9700 model benchmarks, KL receipts, and token hashes are **measured-pending** (no fabricated numbers).

## Results

Generated strictly from verified receipts (`recipe results results/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No verified receipts yet._
<!-- recipe:results:end -->

### Analytical Roofline Projections (ESTIMATE — Measured-Pending)

All throughput numbers below are derived from exact `params.json` / safetensors geometry and verified single-card R9700 ceilings (`631.9 GB/s` DRAM, `380.0 TFLOPS` FP8, `~304 TOPS` INT8, `165.0 TFLOPS` BF16; `2×` TP2 aggregate). Measured `% of roof` values populate exclusively from verified receipts.

| Target | Quant & Placement | Active Read/Tok (GB, ESTIMATE) | Plain DRAM Roof (tok/s, ESTIMATE) | MTP3 Roof (tok/s, ESTIMATE) | % of roof | Status |
|---|---|---:|---:|---:|---|---|
| `2× AMD R9700` (`gfx1201`, TP2, 300 W/card) | All-VRAM `exl3-tiered` (`mistral5-exl3-v1`: integer-K2 `~3.70 bpw` routed + `6–8 bpw` trunk/head + MTP3, `~43–44.5 GiB` VRAM; Pixtral on CPU sidecar) | `4.41` (`2.20`/rank) | `286.6` (`234.7` w/ TP2 P2P) | `411.5` code / `335.3` chat (TP2 sys floor) | pending (measured-pending) | ESTIMATE |

## Repository Layout

- [hardware/r9700x2.toml](hardware/r9700x2.toml) — 2× AMD Radeon AI PRO R9700 (`gfx1201`, 300 W/card, TP2, NVMe pool) referencing verified [hardware/receipts/roofline-r9700x1.json](hardware/receipts/roofline-r9700x1.json).
- [recipes/r9700-x2/recipe.toml](recipes/r9700-x2/recipe.toml) — Schema-2 recipe (`tp = 2`, `context = 512000`, `vision = true`, `prompt-cache-disk = "prompt-cache"`, `mtp-depth = 3`, `TF_POLICY = "exl3_int8=on,kv=nvme,kv_host_mib=1536"`, BetterBench 0.6.1).
- [scripts/vision/pixtral_sidecar.py](scripts/vision/pixtral_sidecar.py) — Apache-2.0 CPU-default on-demand Pixtral 30-layer vision encoder sidecar (`dim = 3072`, `0 GiB` steady-state GPU VRAM).
- [bench/bb-config.json](bench/bb-config.json), [bench/run_betterbench.sh](bench/run_betterbench.sh), [bench/merge_betterbench.py](bench/merge_betterbench.py) — Two-phase BetterBench 0.6.1 runner (`--decode --prefill` + `--concurrency` + JSON merge) at `512,000` context.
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
