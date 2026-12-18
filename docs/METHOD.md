# Methodology & Quantization Plan — Mistral 5 Nano × 2× AMD R9700 (`gfx1201`)

Target checkpoint: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`).

All speed and quality projections in this document are explicitly labeled **(ESTIMATE)** or **(measured-pending)** until verified hardware receipts are generated.

## 1. Base Checkpoint Structure (Metadata-Verified)

Programmatic inspection of all 4 safetensors shard headers (`58.938 GiB` / `63,283,851,710` bytes, `100.162B` logical parameters including Pixtral vision):

- **Routed experts (`90.19B` main across 28 MoE layers + `3.22B` MTP = `93.42B` params):** Stored natively as QAT-packed MXFP4 (`4.25 bpw`, `U8` E2M1 packed weights + `U8` E8M0 block-32 scales = `44.625 GiB` main + `1.594 GiB` MTP).
- **Dense non-expert trunk (`5.07B` text+MTP params, `9.61 GiB` BF16):** 32 GDP linear-attention layers (`3.678 GiB`), 8 DSA sparse-MQA layers (`0.423 GiB` + `0.031 GiB` indexer), 28 shared experts (`1.395 GiB`), 4 dense FFNs (`0.598 GiB`), `tok_embeddings` (`1.500 GiB`), `output.weight` (`1.500 GiB`), latent projections + routers + norms (`0.366 GiB`), and MTP dense (`0.119 GiB`).
- **Pixtral 30-layer vision encoder (`1.670B` params, `3.110 GiB` BF16):** `276` tensors (`dim = 3072` adapter output), kept in `BF16` and served out-of-VRAM via `scripts/vision/pixtral_sidecar.py`.
- **Key difference vs Flash-422B:** Nano uses `router_bias_space = "score"` (Flash uses `"logit"`), `gdp.decay.lower_bound = null` (Flash uses `-20.0`), `dim = 3072`, `expert_latent_dim = 768`, `expert_hidden_dim = 4096`, `n_heads = 16`, `n_kv_heads = 1`, `n_qk_heads = 24`, `n_v_heads = 24`.

## 2. All-VRAM `EXL3-INT8` Quantization Strategy for 2× R9700 (`63.72 GiB`)

Unlike raw (`58.94 GiB`) or trunk-only IQ8R (`56.09 GiB`) checkpoints — which force `13+ GiB/rank` host-RAM expert tiering over PCIe on 2× 32 GiB R9700 — quantizing Nano to **`EXL3-INT8`** achieves **100% all-VRAM residency** with `~21–24 GiB` headroom:

1. **Routed experts (`3.25–3.50 bpw` EXL3-INT8):** Half-bit EXL3 trellis (`w1 = 3.0 bpw`, `w2 = 3.5 bpw`, avg `3.25 bpw`, or up to `3.50 bpw`) decoded directly into `gfx1201` INT8 WMMA (`v_wmma_i32_16x16x16_iu8`), matching the public `kusuriya-labs` proof point (`39.88 GiB` total, mean KLD `0.007221`, Top-1 `95.31%`).
2. **Dense trunk (`6.0 bpw` EXL3-INT8):** GDP (`wq/wk/wv/wo/wo_gate`), DSA (`wq/wk/wv/wo`), shared experts, dense FFNs, and `mtp_linear` quantized to `6.0 bpw` EXL3-INT8, cutting active trunk bandwidth `~2.7×` vs BF16.
3. **Embeddings & `lm_head` (`int8_w32`):** Cuts `output.weight` from `1.500 GiB` → `0.797 GiB` (`0.40 GiB/rank` under TP2) while preserving FP32 logit accumulation (`unemb_logits_in_fp32 = true`).
4. **Sensitive tensors kept in `BF16`/`F32`:** Latent `down_proj`/`up_proj`, DSA Lightning Indexer, routers, norms, conv1d, wide-residual logits, and `router_biases` (`F32`).
5. **500K (`512,000`-token) context + NVMe KV offload ON by default:** FP8 DSA KV (`8 × 528 = 4,224 B/tok`) + FP8 Lightning Indexer (`8 × 132 = 1,056 B/tok`) = `5,280 B/tok` (`2.518 GiB` per 512K stream + `28.1 MiB` GDP state), backed by `kv=nvme` (`--prompt-cache-disk prompt-cache`, `16 GiB` RAM L2 + `128 GiB` NVMe pool).
6. **Native MTP3 + shortlist/quantized draft head:** Built-in 1-layer MoE+DSA MTP (`depth = 3`) paired with a frequency-ranked `49,152`-row shortlist draft `lm_head` (lossless — full trunk `lm_head` verifies every token) and anchor GDP rollback.
7. **Pixtral vision ON by default:** Served on demand via CPU-default `scripts/vision/pixtral_sidecar.py` (`0 GiB` steady-state GPU VRAM).

## 3. Quality Gates & BetterBench 0.6.1

- **Quality Gates (measured-pending):**
  - Forward KL vs native BF16/MXFP4 teacher: `mean KLD <= 0.025` (stretch `<= 0.010`), `Top-1 >= 95.0%`.
  - Task & protocol parity: `recipe scorecard` (grounded, tool-calling chains, MMLU-200), GSM8K, long-context needle up to `512K`, `reasoning_effort` (`low`/`high`/`max`), and Pixtral vision image checks.
  - Exactness: `100%` greedy (`T=0`) token-hash parity between MTP3 and plain decode, and between solo and batched lanes.
- **Benchmarks (measured-pending):**
  - Canonical BetterBench 0.6.1 (`bench/run_betterbench.sh`: `--decode --prefill` then `--concurrency` + `bench/merge_betterbench.py`) using full publishable BetterBench `default.json` + `deep_prefill.json` settings (`runs_per_category = 20`, `warmup = 3`, `unique_nonce = true`, `concurrency = [1, 2, 4, 8, 16]` with `48` requests/level, `prefill_depths = [2000, 8000, 16000, 32000, 64000, 128000, 250000]` with `8` runs / `2` warmup) at `--max-model-len 512000`, stamping `policy` and `power=300W-0mV` provenance notes.
  - Same-host ABBA medians across all 7 headline cells + drafted cells, plus 30-minute cancel soak before promoting to `default`.
