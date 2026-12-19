# Methodology & Quantization Plan — Mistral 5 Nano × 2× AMD R9700 (`gfx1201`)

Target checkpoint: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`).

All measured throughput and feature receipts in this repository come verbatim from live 2× AMD Radeon AI PRO R9700 runs on TensorFold HIP commit `302b4ca0` ([`results/BETTERBENCH_302b4ca0.md`](../results/BETTERBENCH_302b4ca0.md)); analytical projections remain explicitly labeled **(ESTIMATE)**.

## 1. Base Checkpoint Structure (Metadata-Verified)

Programmatic inspection of all 4 safetensors shard headers (`58.938 GiB` / `63,283,851,710` bytes, `100.162B` logical parameters including Pixtral vision):

- **Routed experts (`90.19B` main across 28 MoE layers + `3.22B` MTP = `93.42B` params):** Stored natively as QAT-packed MXFP4 (`4.25 bpw`, `U8` E2M1 packed weights + `U8` E8M0 block-32 scales = `44.625 GiB` main + `1.594 GiB` MTP).
- **Dense non-expert trunk (`5.07B` text+MTP params, `9.61 GiB` BF16):** 32 GDP linear-attention layers (`3.678 GiB`), 8 DSA sparse-MQA layers (`0.423 GiB` + `0.031 GiB` indexer), 28 shared experts (`1.395 GiB`), 4 dense FFNs (`0.598 GiB`), `tok_embeddings` (`1.500 GiB`), `output.weight` (`1.500 GiB`), latent projections + routers + norms (`0.366 GiB`), and MTP dense (`0.119 GiB`).
- **Pixtral 30-layer vision encoder (`1.670B` params, `3.110 GiB` BF16):** `276` tensors (`dim = 3072` adapter output), kept in `BF16` and served out-of-VRAM via `scripts/vision/pixtral_sidecar.py` (`0.00 GiB` GPU VRAM).
- **Key difference vs Flash-422B:** Nano uses `router_bias_space = "score"` (Flash uses `"logit"`), `gdp.decay.lower_bound = null` (Flash uses `-20.0`), `dim = 3072`, `expert_latent_dim = 768`, `expert_hidden_dim = 4096`, `n_heads = 16`, `n_kv_heads = 1`, `n_qk_heads = 24`, `n_v_heads = 24`.

## 2. All-VRAM `EXL3-INT8` Strategy for 2× R9700 (`63.72 GiB`)

Unlike raw (`58.94 GiB`) or trunk-only IQ8R (`56.09 GiB`) checkpoints — which force `13+ GiB/rank` host-RAM expert tiering over PCIe on 2× 32 GiB R9700 — quantizing Nano to **`EXL3-INT8`** achieves **100% all-VRAM residency** (`28.60 GiB / 31.86 GiB` steady VRAM per rank with `16` concurrent slots and `512K` context enabled):

1. **Routed experts (`3.25 bpw` verified / up to `3.50 bpw` custom EXL3-INT8):** Half-bit EXL3 trellis (`w1 = 3.0 bpw` / `K2=6`, `w2 = 3.5 bpw` / `K2=7`, avg `3.25 bpw`) decoded directly into `gfx1201` INT8/FP16 WMMA, verified on `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`39.88 GiB` total, oracle mean KLD `0.007221`, Top-1 `95.31%`). The HIP loader auto-detects both `EXL3-MUL24` (`mul1 = 0x00DCD12D`) and standard `EXL3-MUL1` (`mul1 = 0x83DCD12D`).
2. **Dense trunk (`6.0 bpw` / `K2=12` EXL3-INT8):** GDP (`wq/wk/wv/wo/wo_gate`), DSA (`wq/wk/wv/wo`), shared experts, dense FFNs, and `mtp_linear` quantized to `6.0 bpw` EXL3-INT8, cutting active trunk bandwidth `~2.7×` vs BF16.
3. **Embeddings & `lm_head` (`int8_w32`):** Cuts `output.weight` from `1.500 GiB` -> `0.797 GiB` (`0.40 GiB/rank` under TP2) while preserving FP32 logit accumulation (`unemb_logits_in_fp32 = true`).
4. **Sensitive tensors kept in `BF16`/`F32`:** Latent `down_proj`/`up_proj`, DSA Lightning Indexer (`wq_b`), routers, norms, conv1d, wide-residual logits, and `router_biases` (`F32`).
5. **500K (`512,000`-token) 3-tier NVMe KV offload ON by default:** FP8 DSA KV (`8 × 528 = 4,224 B/tok`) + FP8 Lightning Indexer (`8 × 132 = 1,056 B/tok`) = `5,280 B/tok` (`2.518 GiB` per 512K stream + `28.1 MiB` GDP state), backed by `kv=nvme,kv_host_mib=1536,kv_hot_blocks=2048` (`131,072` hot VRAM tokens -> `1,536 MiB` Host LRU -> `O_DIRECT` NVMe disk) + `--prompt-cache-disk prompt-cache --prompt-cache-gib 15`.
6. **Direct VRAM P2P Ring AllReduce + Graphed MTP3 (`302b4ca0`):** Fused P2P AllReduce + wide-residual write/read/RMSNorm (`comm=P2P-VRAM`, zero host-SHM bounce), Wave 10–13 RDNA4 INT8/FP16 WMMA kernels, native 1-layer MoE+DSA MTP (`--mtp-depth 3`) with a lossless frequency-ranked `49,152`-row shortlist draft `lm_head`, static HIP graphs for single-stream and batched decode/MTP, and anchor GDP rollback.
7. **Pixtral vision ON by default:** Served on demand via CPU-default `scripts/vision/pixtral_sidecar.py` (`--vision-endpoint 127.0.0.1:18950`, `0.00 GiB` steady-state GPU VRAM).

## 3. Verification & Canonical BetterBench 0.6.1

- **Verified Feature Gates (`302b4ca0`, see [`results/BETTERBENCH_302b4ca0.md`](../results/BETTERBENCH_302b4ca0.md)):**
  - Greedy math (`17 * 23`): `exact391=True` (`0.266s`).
  - Live Pixtral CPU Vision (`64×64` red PNG): `red=True` (`0.234s`, `0.00 GiB` GPU VRAM).
  - 16K needle in hot VRAM: `needle=True` (`6,334.4 tok/s`).
  - Forced 3-tier 512K NVMe KV disk spill (`87 MiB` written via `O_DIRECT` to `tf_ml5_kv_*_0.bin`) + reload + exact needle recall: `needle=True`.
- **Canonical BetterBench 0.6.1 (`302b4ca0`, `bench/bb-config.json`):**
  - Single-stream decode (`8` cats × `20` passes + `3` warmup, `T=0.7`, cold nonce): **`152.3 tok/s`** weighted combined (TTFT p50 `75.0 ms`, ITL 1%-low `58.9 t/s`), plain `--no-mtp` **`102.7 tok/s`**.
  - Cold prefill (`2K`–`128K`, `8` runs + `2` warmup/depth): **`6,227.4 tok/s`** @ `8K`, **`6,098.6`** @ `32K`, **`6,031.8`** (p99 `6,100.1`) @ `64K`, **`5,951.0`** @ `128K`.
  - Concurrency (`[1, 2, 4, 8, 16]` × `48` reqs = `240/240` OK): **`146.0 / 215.5 / 274.3 / 368.7 / 406.4 tok/s`**.
- **Remaining kit gates:** Signed `recipe gate` / `recipe soak` receipts and populated `recipes/r9700-x2/gates/hashes.json` `expected["*"]` hashes can be appended via the `recipe` CLI on the target host without changing engine or recipe flags.
