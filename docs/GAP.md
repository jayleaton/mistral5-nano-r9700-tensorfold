# Measured-Roof Gap Analysis — Mistral 5 Nano × 2× AMD R9700 (`gfx1201`)

- **Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`734979ee6f2e51b194a223139ce58b00f7a6dde2`, `72` sublayers / `40` blocks: `32` GDP + `8` DSA + `4` dense FFN + `28` Latent-768 Shortcut MoE + `1` MTP3 + `30`-layer Pixtral vision).
- **Hardware:** `2× AMD Radeon AI PRO R9700` (`gfx1201`, `63.72 GiB` VRAM TP2, `300 W` stock cap/card).
- **Verified per-card ceilings ([../hardware/receipts/roofline-r9700x1.json](../hardware/receipts/roofline-r9700x1.json), scaled 2× for TP2):** DRAM `631.9 GB/s` (`1,263.8` TP2), L2 `7,498.4 GB/s` (`14,996.8` TP2), FP8 `380.0 TFLOPS` (`760.0` TP2), INT8 `~304 TOPS` (`608` TP2), BF16 `165.0 TFLOPS` (`330.0` TP2).

## 1. Headline Cells vs Measured Roof & Best Public `2× R9700`

All TensorFold HIP rows are **measured-pending** (no fabricated numbers).

| Cell | Ours | Best Public (`2× R9700`) | Silicon Roof (`3.25b+Q6+Q8`) | PCIe Gen5 x4 TP2 Floor | Target |
|---|---|---|---:|---:|---|
| `cold.8192` | pending | `6,032` (`64K` med, Radiance `d83b1c34`); `5,519` (`6K`) / `5,243` (`12K`) IQ8R | `52,013 tok/s` (`C=4096`) | `18,310 tok/s` | `12,000–16,000 tok/s` |
| `cold.32768` | pending | `6,032` (`64K` med, Radiance `d83b1c34`); `4,662` (`24K`) / `3,365` (`48K`) IQ8R | `51,657 tok/s` (`C=4096`) | `18,266 tok/s` | `11,000–15,000 tok/s` |
| `cold.131072` | pending | *(not published; `64K` = `6,032` Radiance `d83b1c34`)* | `50,281 tok/s` (`C=4096`) | `18,090 tok/s` | `9,000–13,500 tok/s` |
| `decode.code.x1` (plain) | pending | `71.1 tok/s` Radiance native | `289.8 tok/s` (`3.45 ms`) | `236.9 tok/s` (`4.22 ms`) | `170–210 tok/s` |
| `decode.chat.x1` (plain) | pending | `71.1 tok/s` Radiance native | `289.8 tok/s` | `236.9 tok/s` | `170–210 tok/s` |
| `decode.code.x1.spec` (MTP3) | pending | `163.4` greedy (`71c286c1`); `153.5` BB v1.0 code (`150.2` comb., `d83b1c34`) | `507.2 tok/s` | `415.8 tok/s` | `260–340 tok/s` |
| `decode.chat.x1.spec` (MTP3) | pending | `137.8` BB v1.0 chat (`150.2` comb., `d83b1c34`); `106.0` IQ8R | `413.3 tok/s` | `338.8 tok/s` | `210–280 tok/s` |
| `decode.code.x16` | pending | `330.1` @ x4 (`d83b1c34`); `270.7–456` @ x8 IQ8R | `1,445 tok/s` plain | `1,232 tok/s` plain | `850–1,100 tok/s` |
| `decode.chat.x16` | pending | *(x16 not published)* | `1,445 tok/s` plain | `1,232 tok/s` plain | `750–1,000 tok/s` |
| `context.500k` (`512K` NVMe KV) | pending | *(262K BF16 KV max, no NVMe offload)* | `2.55 GiB`/stream FP8 KV+idx | `< 1.0 s` warm NVMe restore | 512K cold & warm, vision ON |

## 2. Ranked Engine & Quantization Gaps

1. **All-VRAM EXL3-INT8 Pack (`~40.0–42.7 GiB`):** Eliminates Radiance's `13.03 GiB/rank` host-RAM PCIe expert streaming and cuts active decode bytes from `9.32 GB/tok` (native) → `4.36 GB/tok` (`2.18 GB/rank`).
2. **HIP `gfx1201` `mistral5` Family & TP2 (`engine/patches/`, DONE CPU-verified):** 6-patch series exported on `afc940ec` (`tree = 4bb360d2`, 6 `.hsaco` / 53 kernels / 0 spills): 72-sublayer Nano config (`router_bias_space = "score"`, `decay.lower_bound = null`), Tekken v15 tokenizer, Kusuriya `EXL3-MUL24` + `Int8W32` and `EXL3-MUL1` loaders, batched `exl3_int8` WMMA prefill, EP2+TP2 sharding (`latent_out [M, 768]`), 500K `kv=nvme`, MTP3 + 49,152-row shortlist, and Pixtral vision sidecar RPC. Live 2× R9700 profiling & BetterBench 0.6.1 remain pending GPU slot.
3. **MTP3 + Shortlist/Quantized Draft `lm_head` + Anchor GDP Rollback:** Cuts 3-draft head bandwidth `5.3×` (`49,152` vs `262,144` rows) with exact trunk verify (`100%` greedy parity).
4. **500K `kv=nvme` Integration + Pixtral Sidecar Splice:** Wire `TF_POLICY="exl3_int8=on,kv=nvme,kv_host_mib=1536"` and TCP RPC client for `scripts/vision/pixtral_sidecar.py` (`dim = 3072`).
