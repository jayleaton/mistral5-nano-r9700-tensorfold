# Mistral 5 Nano 95B-A7B — 2× AMD Radeon AI PRO R9700 (`gfx1201`, TP2)

Kit-v2 (`schema = 2`) recipe for serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`exl3-tiered` `mistral5-exl3-v1` all-VRAM quant, **500K / `512,000`-token context with NVMe KV offload ON by default**, native MTP3, and **Pixtral 30-layer vision ON by default**) on **2× AMD Radeon AI PRO R9700** (`gfx1201`, `63.72 GiB` total VRAM, `300 W` stock cap/card).

## Results

Generated strictly from verified receipts (`recipe results receipts/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No verified receipts yet._
<!-- recipe:results:end -->

## Configuration Highlights

- **Hardware profile:** `r9700x2` ([../../hardware/r9700x2.toml](../../hardware/r9700x2.toml)), 300 W stock board cap per card, verified single-card `gfx1201` roofline receipt (`631.9 GB/s` DRAM, `7,498.4 GB/s` L2, `380.0 TFLOPS` FP8, `165.0 TFLOPS` BF16; scaled 2× by `recipe roofline` for `tp = 2`).
- **All-VRAM EXL3 (`mistral5-exl3-v1`) quant:** Integer-`K2` `exl3-tiered` (`<= 44.5 GiB` target, `~22.6–23.4 GiB/card` with sidecar vision) so 100% of text + MTP3 weights reside in 2× R9700 VRAM with `~8.5–9.2 GiB/card` headroom (zero host-RAM expert tiering).
- **500K context + NVMe KV offload (ON by default):** `512,000` tokens/stream (`2.52 GiB` FP8 KV + FP8 Lightning Indexer per full 512K stream), `TF_POLICY="exl3_int8=on,kv=nvme,kv_host_mib=1536"`, `--prompt-cache-disk prompt-cache` (`16 GiB` RAM L2 + `128 GiB` NVMe pool).
- **Pixtral vision (ON by default):** Enabled in `[profile.default]` (`--vision`) via [../../scripts/vision/pixtral_sidecar.py](../../scripts/vision/pixtral_sidecar.py) (`--device cpu`, `dim = 3072`, `0 GiB` steady-state GPU VRAM).
- **Sampling & speculation:** Native 1-layer MoE+DSA MTP (`--mtp-depth 3`) + Mistral recommended sampling (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`) and deterministic greedy (`T = 0`) gates.
