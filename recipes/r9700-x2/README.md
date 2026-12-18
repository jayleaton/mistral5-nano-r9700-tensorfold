# Mistral 5 Nano 95B-A7B — 2× AMD Radeon AI PRO R9700 (`gfx1201`, TP2)

Kit-v2 (`schema = 2`) recipe for serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` `3.25bpw` immediate bring-up pack — `39.88 GiB`, Mean KLD `0.007221`, Top-1 `95.31%` — and compatible with custom `mistral5-exl3-v1` packs), **500K / `512,000`-token context with NVMe KV offload ON by default**, all proven Qwen 1× R9700 HIP policy levers, native MTP3 + `49,152`-row shortlist, and **Pixtral 30-layer vision ON by default** on **2× AMD Radeon AI PRO R9700** (`gfx1201`, `63.72 GiB` total VRAM, `300 W / 0 mV` stock cap/card).

## Results

Generated strictly from verified receipts (`recipe results receipts/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No verified receipts yet._
<!-- recipe:results:end -->

## Configuration Highlights

- **Hardware profile:** `r9700x2` ([../../hardware/r9700x2.toml](../../hardware/r9700x2.toml)), 300 W stock board cap per card, verified single-card `gfx1201` roofline receipt (`631.9 GB/s` DRAM, `7,498.4 GB/s` L2, `380.0 TFLOPS` FP8, `165.0 TFLOPS` BF16; scaled 2× by `recipe roofline` for `tp = 2`).
- **All-VRAM EXL3-INT8 bring-up pack & custom pack compatibility:** Pins `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`, `39.88 GiB` stored, `config/kusuriya-3.25bpw.sha256`, `~20 GiB/card`, `~23.7 GiB` combined headroom) for immediate bring-up while remaining compatible with custom `mistral5-exl3-v1` packs (`<= 44.5 GiB`, `config/pack.sha256`). Zero host-RAM expert tiering.
- **Proven Qwen 1× R9700 HIP policy & prompt cache:** `TF_POLICY="exl3_int8=on,hc_i8=on,head_screen=on,kv=nvme,kv_host_mib=1536,kv_hot_blocks=256,mtp=on,mtp_shortlist=49152"`, `--prompt-cache-gib 15`, `--prompt-cache-disk prompt-cache` (`128 GiB` NVMe pool), stock `300 W / 0 mV` clocks, and `xgrammar v0.2.8` structured outputs.
- **Canonical BetterBench 0.6.1:** `passes = 20`, `warmup = 3`, `concurrency = [1, 2, 4, 8, 16]` (`48` requests/level), `prefill_depths = [2000, 8000, 16000, 32000, 64000, 128000, 250000]` (`8` runs / `2` warmup) matching BetterBench `default.json` + `deep_prefill.json`.
- **Pixtral vision (ON by default):** Enabled in `[profile.default]` (`--vision`) via [../../scripts/vision/pixtral_sidecar.py](../../scripts/vision/pixtral_sidecar.py) (`--device cpu`, `dim = 3072`, `0 GiB` steady-state GPU VRAM; pass `--vision-model` or place companion `vision.safetensors` alongside text+MTP packs).
- **Sampling & speculation:** Native 1-layer MoE+DSA MTP (`--mtp-depth 3`) + Mistral recommended sampling (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`) and deterministic greedy (`T = 0`) gates.
