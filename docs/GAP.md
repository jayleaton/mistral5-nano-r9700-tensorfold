# Measured-Roof Gap Analysis — Mistral 5 Nano × 2× AMD R9700 (`gfx1201`)

- **Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`734979ee6f2e51b194a223139ce58b00f7a6dde2`, `72` sublayers / `40` blocks: `32` GDP + `8` DSA + `4` dense FFN + `28` Latent-768 Shortcut MoE + `1` MTP3 + `30`-layer Pixtral vision), served with `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`, `39.88 GiB`, oracle Mean KLD `0.007221`, Top-1 `95.31%`).
- **Engine:** TensorFold HIP TP2 `302b4ca0eba07856597d02b9991fc5647d25556e` (`engine/patches/` 8-patch series on upstream `afc940ec`, tree `3596cedef8c1e9930e96c0359dbc5a24cc56109d`, `29` `gfx1201` `.hsaco` code objects, `comm=P2P-VRAM`).
- **Hardware:** `2× AMD Radeon AI PRO R9700` (`gfx1201`, `63.72 GiB` VRAM TP2, `300 W` stock cap/card, PCIe Gen5 x8/x8 P2P `25.17 GB/s` agg, steady VRAM `28.60 GiB / 31.86 GiB` per rank, `0.00 GiB` Vision VRAM).
- **Verified per-card ceilings ([../hardware/receipts/roofline-r9700x1.json](../hardware/receipts/roofline-r9700x1.json), scaled 2× for TP2):** DRAM `631.9 GB/s` (`1,263.8` TP2), L2 `7,498.4 GB/s` (`14,996.8` TP2), FP8 `380.0 TFLOPS` (`760.0` TP2), INT8 `~304 TOPS` (`608` TP2), BF16 `165.0 TFLOPS` (`330.0` TP2).

## 1. Headline Cells vs Measured Roof & Best Public `2× R9700`

All TensorFold HIP numbers below are verbatim canonical BetterBench `0.6.1` receipts from [`results/BETTERBENCH_302b4ca0.md`](../results/BETTERBENCH_302b4ca0.md) (`bench/bb-config.json`, `T=0.7`, cold nonce, all production features ON simultaneously).

| Cell | Ours (`302b4ca0`, All ON) | Best Public (`2× R9700`) | Silicon Roof (`3.25b+Q6+Q8`) | % of Silicon Roof | × Best Public |
|---|---:|---|---:|---:|---:|
| `cold.8192` | **`6,227.4 tok/s`** | `5,958` (`2.3K`) / `6,032` (`64K` Radiance `d83b1c34`); `5,519` (`6K`) IQ8R | `52,013 tok/s` (`C=4096`) | `12.0%` | `1.03–1.13×` |
| `cold.32768` | **`6,098.6 tok/s`** | `6,032` (`64K` med, Radiance `d83b1c34`); `4,662` (`24K`) / `3,365` (`48K`) IQ8R | `51,657 tok/s` (`C=4096`) | `11.8%` | `1.01–1.31×` |
| `cold.65536` | **`6,031.8 tok/s`** (p99 `6,100.1`) | `6,032` (`64K` med, Radiance `d83b1c34`) | `51,100 tok/s` (`C=4096`) | `11.8%` | `1.00×` (parity) |
| `cold.131072` | **`5,951.0 tok/s`** | *(not published; `64K` = `6,032` Radiance `d83b1c34`)* | `50,281 tok/s` (`C=4096`) | `11.8%` | first public `128K` |
| `decode.code.x1` (plain, `--no-mtp`) | **`102.7 tok/s`** | `71.1 tok/s` Radiance native | `289.8 tok/s` (`236.9` TP2 P2P) | `35.4%` (`43.4%` TP2) | **`1.44×` (+44.4%)** |
| `decode.combined.x1.spec` (MTP3, 8 cats × 20) | **`152.3 tok/s`** (TTFT `75.0 ms`) | `150.2 tok/s` BB v1.0 combined (Radiance `d83b1c34`) | `413.3–507.2 tok/s` | `30.0–36.8%` | **`1.014×` (+1.4%)** |
| `decode.code.x1.spec` (MTP3) | **`155.1 tok/s`** | `153.5` BB v1.0 code (Radiance `d83b1c34`); `163.4` greedy (`71c286c1`) | `507.2 tok/s` (`415.8` TP2 P2P) | `30.6%` (`37.3%` TP2) | **`1.010×` (+1.0% BB)** |
| `decode.chat.x1.spec` (MTP3) | **`139.6 tok/s`** | `137.8` BB v1.0 chat (Radiance `d83b1c34`); `106.0` IQ8R | `413.3 tok/s` (`338.8` TP2 P2P) | `33.8%` (`41.2%` TP2) | **`1.013×` (+1.3% BB)** |
| `decode.math` / `json` (MTP3) | **`169.5`** / **`174.9 tok/s`** | `158.2` / `172.0` BB v1.0 (Radiance `d83b1c34`) | `507.2 tok/s` | `33.4%` / `34.5%` | **`1.071×` / `1.017×`** |
| `decode.conc` (`x1 / x2 / x4 / x8 / x16`) | **`146.0 / 215.5 / 274.3 / 368.7 / 406.4 tok/s`** (`240/240` OK) | `330.1` @ x4 (`d83b1c34`); `270.7–456` @ x8 IQ8R; *x16 not published* | `1,445 tok/s` plain (`1,232` TP2) | `28.1%` (`33.0%` TP2) | first public `x16` |
| `context.500k` (`512K` NVMe KV + Vision) | **PASS** (`87 MiB` `O_DIRECT` spill + reload + needle; Vision `red=True` `0.00 GiB` VRAM) | *(262K BF16 KV max, no NVMe offload)* | `2.55 GiB`/stream FP8 KV+idx | verified live | first public `512K` |

## 2. Closed Milestones & Remaining Headroom Toward Silicon Roof

1. **All-VRAM EXL3-INT8 Pack (`39.88 GiB`, CLOSED):** Eliminates host-RAM expert tiering (`28.60 GiB / 31.86 GiB` steady VRAM per rank) and cuts active decode bytes from `9.32 GB/tok` (native) -> `4.36 GB/tok` (`2.18 GB/rank`).
2. **HIP `gfx1201` TP2 Engine (`302b4ca0`, CLOSED):** 8-patch series on `afc940ec` (`tree = 3596cede`, `29` `.hsaco` objects): direct VRAM P2P Ring AllReduce (`comm=P2P-VRAM`, zero host-SHM bounce), Wave 10–13 RDNA4 INT8/FP16 WMMA kernels (`43 VGPR / 0 spills`), parallel LDS-atomic MoE bucket sort, static HIP graphs (`B=1` plain/MTP3, `B=2..16` batched decode, `B=2..8` batched MTP), 49,152-row lossless draft shortlist, 3-tier `512K` `kv=nvme`, and live Pixtral CPU vision sidecar (`0.00 GiB` GPU VRAM).
3. **Next Headroom to Roof (`152.3 -> 260+ tok/s` decode, `6.2K -> 18K+ tok/s` prefill, `406 -> 850+ tok/s` x16):**
   - **Prefill (`12%` of silicon roof):** Further overlap of `comm_stream` FP8 P2P AllReduce with routed/shared EXL3 WMMA GEMM and latent-space (`dim=768`) MoE reduction fusion.
   - **Batched `x4..x16` (`28.1%` of plain roof):** Deepen batched MTP (`depth > 1`) and expand Wave 13 FP16 WMMA fusion across MoE + attention projections.
   - **Single-stream MTP3 (`30–37%` of roof):** Continue fusing small-kernel launch chains inside static HIP graphs and tightening EXL3 `K2=6/7/12` register decode throughput.
