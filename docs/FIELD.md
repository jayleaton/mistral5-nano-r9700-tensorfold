# Public Field Scan — Mistral 5 Nano 95B-A7B × 2× AMD R9700 (`gfx1201`)

Scan date: 2026-12-18 (~24 hours after the 2026-12-17 release of `mistralai/NemoChonk-Nano-95B-A7B-Preview`, sha `734979ee6f2e51b194a223139ce58b00f7a6dde2`).

## Key Findings

1. **Public 2× R9700 (`gfx1201`) benchmarks already exist** via Radiance (`constantix/radiance-nemochonk` and `1337Hero/nemochonk-nano-native-radiance`, Apache-2.0): up to **`160.2 tok/s`** greedy MTP3 with a `49,152`-row shortlist draft head (`71.1 tok/s` plain), **`123.8 tok/s`** median BetterBench `--quick` (`IQ8R` trunk), **`5,519 tok/s`** cold 6K prefill, and **`270.7–456 tok/s`** at 8 concurrent streams.
2. **Radiance's native (`58.79 GiB`) and IQ8R (`56.09 GiB`) containers do not fit all-VRAM on 2× 32 GiB R9700**, forcing `placement: expert_tiered` (`13.03 GiB/rank` of experts streaming over PCIe from host RAM).
3. **`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`, MIT quantizer in `kusuriya-labs/shelf`)** proves that `EXL3-INT8` (`w1 = 3.0 bpw`, `w2 = 3.5 bpw`, `6.0 bpw` trunk, `int8_w32` embed/head, MTP included) fits in **`39.88 GiB`** (`~20 GiB/card`, `~23.7 GiB` combined headroom on 2× R9700!) with **Mean KLD `0.007221`** and **Top-1 agreement `95.31%`** vs the FP32 oracle.

## 1. Public `2× R9700` & AMD ROCm Results

| Date | Source | Hardware | Engine | Quant | Cold Prefill | Plain Decode | Drafted Decode (MTP3) | Concurrent | License |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | `constantix/radiance-nemochonk` (`ec9bfa04`) | 2× R9700 TP2 | Radiance `mistrallarge5` | Native BF16 + MXFP4 (`58.79 GiB`), vision in RAM | `5,958 tok/s` (`2.3K`) | `71.1 tok/s` (`12.7 ms`) | `137.4` → **`160.2 tok/s`** w/ 49K shortlist (`17.1 ms`) | — | Apache-2.0 |
| 2026-12-18 | `1337Hero/nemochonk-nano-native-radiance` | 2× R9700 TP2 (300 W) | Radiance PR #1394 | IQ8R trunk + MXFP4 (`56.09 GiB`, `13 GiB/rank` host RAM) | `5,519` (`6K`) / `4,662` (`24K`) / `3,365` (`48K`) | — | **`123.8`** BetterBench med (`119.1` code, `106.0` chat) | x4: `229.7`; x8: `270.7` (`456` PR author 210 W) | Apache-2.0 |
| 2026-12-18 | Same card (`1337Hero` baseline) | 2× R9700 | `llama.cpp` #35025 (Vulkan) | `Q8_0` trunk + MXFP4 | `557` (`1.5K`) / `536` (`48K`) | — | `76.7 tok/s` med | x8: `69.9` | MIT |
| 2026-12-18 | `kusuriya-labs/shelf` (`4326dfd8`) | 2× R9700 TP2 | Shelf (native HIP) | `EXL3-INT8` `3.25 bpw` (`39.96 GiB`, `KLD 0.0072`) | pending | pending | pending (Stage 4 MTP3) | pending | MIT |
| 2026-12-18 | `kisentech/nemochonk-hip` | RX 7800 XT + RX 9060 XT (16G+16G) | Standalone HIP | Native MXFP4 + FP8 trunk (15 VRAM / 13 host) | `211.9` (`pp512`) / `184.6` (`6.1K`) | `39.5–40.95 tok/s` (`131K` ctx) | optional `--mtp` | — | MIT |
| 2026-12-18 | `boomskats/gufochonk` | Strix Halo (`gfx1151`, 128 GiB) | Gufo + `llama.cpp` ROCm 10.2 | `Q8_0` trunk + MXFP4 + BF16 Pixtral | `597 tok/s` (`30.6K`) | `26.4 tok/s` (`30.6K`) | `41.4` (`30.6K`) / `49.1` (`3.2K`) | — | MIT |

## 2. Public NemoChonk-Nano Quants Scanned

| Artifact | Format | Size | Fits 2× R9700 (`63.72 GiB`) All-VRAM? | Quality Evidence |
|---|---|---:|---|---|
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | BF16 trunk + MXFP4 experts + MTP + Pixtral | `58.94 GiB` | No (leaves only `4.78 GiB` total) | Reference teacher |
| `1337Hero/nemochonk-nano-native-radiance` (`iq8r`) | IQ8R trunk (152 linears) + MXFP4 experts | `56.09 GiB` | No (`13.03 GiB/rank` host RAM tiering required) | `+0.007 ± 0.004` nats (179t) |
| `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`MXFP4`) | `Q8_0` trunk + MXFP4 (+ `3.14 GiB` `mmproj`) | `55.78 GiB` | No (tight/OOM at 500K + x16) | Lossless experts |
| `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`IQ2_M`) | imatrix `IQ2_M` experts + `Q8_0` trunk | `34.49 GiB` | Yes (`~29 GiB` headroom) | None published |
| `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`) | EXL3-INT8 (`3.0b` w1 / `3.5b` w2, `6.0b` trunk, `int8_w32` head) | `39.88 GiB` | **Yes (`~23.7 GiB` VRAM headroom + 500K KV)** | **Mean KLD `0.007221`, Top-1 `95.31%`** |
| `Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw` | EXL3 1.5.4 MCG (text-only, no MTP/vision) | `22.66 GiB` | Yes (fits 1× 32 GiB card) | Mean KLD `0.1322`, Top-1 `82.14%` (too lossy) |

## 3. Upstream Engine Support Summary

- **`ashhart/TensorFold`:** PR #10355 merged (`engines/vulkan_tf/` BF16/MXFP4 Nano); PR #10335 open (Metal Nano); PR #10229 closed draft (CUDA Nano). Root `zig/` HIP `mistral5` TP2 support is tracked in `engine/patches/`.
- **`ggml-org/llama.cpp`:** #35028 & #35052 merged (Nano + Flash + MTP); #35025 open (GDP replay).
- **`vllm-project/vllm`:** #75326 (model), #75400 (ROCm `gfx950`), #75369/#75372 (HiSparse KV), #75378 (quantized draft head).
- **`sgl-project/sglang`:** #59277, #59290, #59396 (MI355X), #59418 (Triton GDP for ROCm).
- **Drafters:** No external DFlash2 or EAGLE-3 drafter exists yet; built-in 1-layer MoE+DSA MTP (`depth = 3`) + shortlist/quantized draft `lm_head` + copy drafts are the active path.
