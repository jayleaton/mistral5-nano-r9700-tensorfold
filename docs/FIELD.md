# Public Field Scan — Mistral 5 Nano 95B-A7B × 2× AMD R9700 (`gfx1201`)

Scan date: 2026-12-20 (updated with verified TensorFold HIP `03e39d5c` release receipts on stock `300 W / 0 mV` 2× R9700 with `--vision` ON; base checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview`, sha `734979ee6f2e51b194a223139ce58b00f7a6dde2`).

## Key Findings

1. **TensorFold HIP `03e39d5c` (this recipe, `2026-12-20`, stock `300 W / 0 mV`, `--vision` ON, all-VRAM + 512K NVMe KV):** Reached **`11,852.0 tok/s`** BetterBench `0.6.1` 64K prefill (`47,497` tok; **`12,053.0 tok/s`** hot; `2K..250K` `21/21` OK including `128K: 3,127.2` and `250K: 1,500.7 tok/s` via `kv=nvme`), **`234.5 tok/s`** `B=1` combined decode (`5×8` cat; `90.1 t/s` 1%-low ITL = `11.1 ms`; `summarization 259.0`, `file_edit 257.9`, `math 252.4`, `json 252.2`, `code 240.3`, `reasoning 223.0`, `chat 215.3`, `prose 188.6`; TTFT p50 **`33.5–33.8 ms`** raw / **`61 ms`** BB), **`584.3 tok/s`** at `x8` (`88.4`/req, TTFT `136.4 / 137.6 ms`) and **`654.5 tok/s`** at `x16` (`66.3`/req, TTFT `269.3 / 270.1 ms`, `16/16` OK across all levels), Pixtral vision `64×64` red PNG -> `'Red'` at **`0.00 GiB`** GPU VRAM, and **4/4 Coding-Acceptance Gates PASS** in **`14.1 s`** (`multi_chat 75.68 tok/s` interleaved decode). Receipts: [`results/bb_03e39d5c.json`](../results/bb_03e39d5c.json) & [`results/coding-acceptance.json`](../results/coding-acceptance.json).
2. **External `2× R9700` Radiance bar (`commit 0c901e248`, `2026-12-19T11:12Z`, BetterBench `v26.12.1.1`, `20` passes/cat, `T=0.7`, cold nonce):** `2× R9700` TP2 (`300 W`, `-70 mV` UV, `iq8r-rtn-mxfp4`, `mtp-q2-spec7-adaptive`, `fp8` KV, `expert_tiered`, `1M` max ctx) reached **`247.3 tok/s`** combined decode (`json 291.8`, `file_edit 282.0`, `summ 266.2`, `math 265.9`, `code 248.6`, `chat 223.2`, `reason 216.7`, `prose 205.2`; TTFT p50 **`44 ms`**, stream-update gap `9.8–10.7 ms` med / `13.8 ms` p99), **`11,687 tok/s`** 64K prefill, and **`715.9 tok/s`** aggregate at `x8` (`100.7`/req, `48/48` OK). Earlier Radiance baselines (`constantix/radiance-nemochonk` `d83b1c34`, `1337Hero/nemochonk-nano-native-radiance`) reached `150.2` BB combined (`163.4` greedy), `6,032` 64K prefill, and `270.7–456` at `x8`.
3. **Radiance's native (`58.79 GiB`) and IQ8R (`56.09 GiB`) containers do not fit all-VRAM on 2× 32 GiB R9700**, forcing `placement: expert_tiered` (`13.03 GiB/rank` of experts streaming over PCIe from host RAM).
4. **`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`, MIT quantizer in `kusuriya-labs/shelf`)** proves that `EXL3-INT8` (`w1 = 3.0 bpw`, `w2 = 3.5 bpw`, `6.0 bpw` trunk, `int8_w32` embed/head, MTP included) fits in **`39.88 GiB`** (`~20 GiB/card`, `~23.7 GiB` combined headroom on 2× R9700!) with **Mean KLD `0.007221`** and **Top-1 agreement `95.31%`** vs the FP32 oracle.

## 1. Public `2× R9700` & AMD ROCm Results

| Date | Source | Hardware | Engine | Quant | Cold Prefill | Plain Decode | Drafted Decode (MTP) | Concurrent | License |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-20 | **This recipe (`03e39d5c`, BB `0.6.1`, `--vision` ON)** | 2× R9700 TP2 (`300 W / 0 mV` stock) | TensorFold HIP (`comm=P2P-VRAM`, `dag_overlap=on`, `auto_continue=on`) | All-VRAM (`placement=vram`), `512K` `kv=nvme`, `--mtp-depth 3 --mtp-head-bits 4`, `mtp_batch_depth=2` | **`11,852.0 tok/s`** (`64K` BB; **`12,053.0`** hot; `128K: 3,127.2`, `250K: 1,500.7` NVMe KV) | — | **`234.5`** BB comb. (`240.3` code, `215.3` chat, `252.2` json, `257.9` edit, `252.4` math, `259.0` summ; TTFT `33.5–33.8 ms` raw / `61 ms` BB; `90.1 t/s` 1%-low) | x8: **`584.3`** (`88.4`/req); x16: **`654.5`** (`66.3`/req, `16/16` OK) | Apache-2.0 |
| 2026-12-19 | Radiance (`commit 0c901e248`, BB `v26.12.1.1`) | 2× R9700 TP2 (300 W, `-70 mV`) | Radiance (`tp_wire: exact`) | `iq8r-rtn-mxfp4`, `fp8` KV (`1M` ctx), `expert_tiered`, `mtp-q2-spec7-adaptive` | **`11,687 tok/s`** (`64K`) | — | **`247.3`** BB comb. (`248.6` code, `223.2` chat, `291.8` json, `282.0` edit; TTFT `44 ms`) | x8: **`715.9`** (`100.7`/req, `48/48` OK) | Apache-2.0 |
| 2026-12-18 | `constantix/radiance-nemochonk` (`d83b1c34`) | 2× R9700 TP2 | Radiance `mistrallarge5` | Native BF16 + MXFP4 (`58.79 GiB`), `expert_tiered`, FP8 KV, vision in RAM | **`6,032 tok/s`** (`64K` med) | `71.1 tok/s` (`12.7 ms`) | **`150.2`** BB v1.0 (`153.5` code, `137.8` chat); **`163.4`** greedy w/ 49K shortlist + int8 head | x4: **`330.1`** | Apache-2.0 |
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

- **`ashhart/TensorFold`:** PRs `#10355` & `#10388` merged (`engines/vulkan_tf/` BF16/MXFP4 Nano + tool recovery); `#10403` merged (`mlx_tf` Tekken BPE init + scoped Mistral tools); `#10362` open (`mistral5-cuda` `sm_121a`, `64 tok/s c=1`); `#10335` open (Metal Nano). Root `zig/` HIP `mistral5` TP2 (`03e39d5c`, Waves 1–47) lives in `engine/patches/`.
- **`ggml-org/llama.cpp`:** `#35028` & `#35052` merged (Nano + Flash + MTP); `#35025` open (GDP replay).
- **`vllm-project/vllm`:** `#75326` **merged** (2026-12-18 17:29Z); `#75682` open (DGX Spark & RTX Blackwell); `#75400` open (ROCm `gfx950`); `#75369/#75372` (HiSparse KV); `#75378` (quantized draft head).
- **`sgl-project/sglang`:** `#59462` merged (deployment cookbook); `#59465`, `#59277`, `#59290`, `#59396`, `#59418` open.
- **`kusuriya-labs/shelf`:** Landed Mistral 5 RotG4 K4V4 KV + MTP FP8 (`5e45575c`), GPU-side Gumbel-Max sampling (`05b68afb`), and EXL3 Prefill MoE + TP2 P2P+WR fusion (`afa46130`).
- **Drafters:** Built-in 1-layer MoE+DSA MTP (`--mtp-depth 3 --mtp-head-bits 4`, `mtp_batch_depth=2`) remains the active speculation path.
