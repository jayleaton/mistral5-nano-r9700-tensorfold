# Mistral 5 Nano 95B-A7B — 2× AMD Radeon AI PRO R9700 (`gfx1201`, TP2)

Kit-v2 (`schema = 2`) recipe for serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` `3.25bpw` — `39.88 GiB`, Mean KLD `0.007221`, Top-1 `95.31%` — and compatible with custom `mistral5-exl3-v1` packs) on **2× AMD Radeon AI PRO R9700** (`gfx1201`, `63.72 GiB` total VRAM, `300 W / 0 mV` stock cap/card, PCIe Gen5 x8/x8 P2P `25.17 GB/s` agg) with **512K context + 3-tier NVMe KV offload**, **graphed MTP3 + 49,152-row shortlist**, **direct VRAM P2P AllReduce (`comm=P2P-VRAM`)**, and **Pixtral 30-layer CPU vision sidecar (`0.00 GiB` GPU VRAM)** all ON simultaneously.

## Results

Verified canonical BetterBench 0.6.1 receipts on engine `302b4ca0` (8-patch series on `afc940ec`, tree `3596cede`, all features ON; full report in [../../results/BETTERBENCH_302b4ca0.md](../../results/BETTERBENCH_302b4ca0.md)):

| Cell (`bb-config.json`, `T=0.7`, cold nonce) | Measured (`302b4ca0`) | Silicon Roof (`2× R9700`) | % of roof |
|---|---:|---:|---:|
| Plain Decode (`--no-mtp`, greedy code) | **`102.7 tok/s`** | `289.8 tok/s` | `35.4%` |
| BB 0.6.1 Decode Combined (8 cats × 20 passes) | **`152.3 tok/s`** (TTFT `75.0 ms`) | `413.3–507.2 tok/s` | `30.0–36.8%` |
| BB 0.6.1 Decode `code` / `chat` / `json` / `math` | **`155.1` / `139.6` / `174.9` / `169.5 tok/s`** | `413.3–507.2 tok/s` | `30.6–34.5%` |
| BB 0.6.1 Prefill `8K` / `32K` / `64K` / `128K` | **`6,227.4` / `6,098.6` / `6,031.8` / `5,951.0 tok/s`** | `50,281–52,013 tok/s` | `11.8–12.0%` |
| BB 0.6.1 Concurrency `x1 / x2 / x4 / x8 / x16` (`240/240` OK) | **`146.0 / 215.5 / 274.3 / 368.7 / 406.4 tok/s`** | `1,445 tok/s` (`x16`) | `28.1%` (`x16`) |

<!-- recipe:results:start -->
_No signed `recipe` CLI receipts yet — see verified canonical BetterBench 0.6.1 receipts in [../../results/BETTERBENCH_302b4ca0.md](../../results/BETTERBENCH_302b4ca0.md) above._
<!-- recipe:results:end -->

## Configuration Highlights

- **Engine pin (`[engine.hip]`):** Upstream `ashhart/TensorFold` `afc940ec789cfa6236a10f82cd3294696c1c44dd` + 13 patches (`patches/` -> `engine/patches/`), `git am` replay-verified to tree `9a5649d0464a9ce024360cd9fc32c74ec8735375` (`50cf5847`, Wave 14A–14C + Tekken v15 OpenAI tool calling + uniform 512K multi-slot NVMe KV + fair scheduler + prefix reuse + `/metrics`, verified live with Gates A–D in [../../results/coding-acceptance.json](../../results/coding-acceptance.json)), building `mistral5-hip-server`, `mistral5-verify`, and `33` `gfx1201` `.hsaco` code objects (`build_kernels.sh`, `-Doptimize=ReleaseFast`). Canonical BetterBench `0.6.1` receipts above were measured on `302b4ca0` (patches `0001`–`0008`).
- **Hardware profile:** `r9700x2` ([../../hardware/r9700x2.toml](../../hardware/r9700x2.toml)), 300 W stock board cap per card, `ROCR_VISIBLE_DEVICES=0,1` (hides any 2 GiB iGPU), steady VRAM `28.60 GiB / 31.86 GiB` per rank (`3.26 GiB` headroom/rank), verified single-card `gfx1201` roofline receipt (`631.9 GB/s` DRAM, `7,498.4 GB/s` L2, `380.0 TFLOPS` FP8, `165.0 TFLOPS` BF16; scaled 2× by `recipe roofline` for `tp = 2`).
- **All-VRAM EXL3-INT8 pack & custom pack compatibility:** Pins `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`, `39.88 GiB` stored, `config/kusuriya-3.25bpw.sha256`) while remaining compatible with custom `mistral5-exl3-v1` packs (`<= 44.5 GiB`, `config/pack.sha256`). Zero host-RAM expert tiering.
- **Verified HIP runtime policy & prompt cache:** `TF_POLICY="exl3_int8=on,kv=nvme,kv_host_mib=1536,kv_hot_blocks=2048,graphs=on,shm_ar=on"`, `--prompt-cache-gib 15`, `--prompt-cache-disk prompt-cache` (`128 GiB` NVMe pool, verified 3-tier VRAM -> Host LRU -> `O_DIRECT` NVMe disk spill & exact needle reload), stock `300 W / 0 mV` clocks, and `xgrammar v0.2.8` structured outputs.
- **Canonical BetterBench 0.6.1:** `passes = 20`, `warmup = 3`, `concurrency = [1, 2, 4, 8, 16]` (`48` requests/level), `prefill_depths = [2000, 8000, 16000, 32000, 64000, 128000, 250000]` (`8` runs / `2` warmup) matching BetterBench `default.json` + `deep_prefill.json`.
- **Pixtral vision (ON by default):** Enabled in `[profile.default]` (`--vision --vision-endpoint 127.0.0.1:18950`) via [../../scripts/vision/pixtral_sidecar.py](../../scripts/vision/pixtral_sidecar.py) (`--device cpu`, `dim = 3072`, `0.00 GiB` steady-state GPU VRAM; verified live `red=True` in `0.234s`).
- **Sampling & speculation:** Native 1-layer MoE+DSA MTP (`--mtp-depth 3 --mtp-shortlist 49152`), static HIP graphs for `B=1` plain/MTP3 and `B=2..16` batched decode/MTP, Mistral recommended sampling (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`), and deterministic greedy (`T = 0`) gates.
