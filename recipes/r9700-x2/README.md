# Mistral 5 Nano 95B-A7B — 2× AMD Radeon AI PRO R9700 (`gfx1201`, TP2)

Kit-v2 (`schema = 2`) recipe for serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` `3.25bpw` — `39.88 GiB`, Mean KLD `0.007221`, Top-1 `95.31%` — and compatible with custom `mistral5-exl3-v1` and MXFP4+Int8W32 checkpoints) on **2× AMD Radeon AI PRO R9700** (`gfx1201`, `63.72 GiB` total VRAM, `300 W / 0 mV` stock cap/card, PCIe Gen5 x8/x8 P2P `25.17 GB/s` agg) with **512K context + 3-tier NVMe KV offload**, **MTP3 + 4-bit draft head (`--mtp-depth 3 --mtp-head-bits 4`)**, **2-stream `dag_overlap=on` + `auto_continue=on`**, **direct VRAM P2P AllReduce (`comm=P2P-VRAM`)**, and **Pixtral 30-layer CPU vision sidecar (`0.00 GiB` GPU VRAM)** all ON simultaneously.

## Results

> **For coding work, use the default `EXL3-INT8` (`3.25bpw`) checkpoint:** At `~20–22 GiB`/card, it leaves `~8.8–10.5 GiB` free VRAM per card — enough to keep **3+ concurrent 400K–450K streams purely in GPU VRAM** (`~2.19 GiB` per 400K stream) before spilling to Host RAM → NVMe. The `03e39d5c` peak-throughput receipts below were measured on `IQ8R-MXFP4` (`~55 GiB`, `~2.3 GiB`/card free VRAM); EXL3-INT8 kernel tuning is the next step.

Verified BetterBench 0.6.1 receipts on engine `03e39d5c` (14-patch series on `afc940ec`, tree `d0777b37`, stock `300 W / 0 mV`, `--vision` ON; full receipts in [../../results/bb_03e39d5c.json](../../results/bb_03e39d5c.json) and [../../results/coding-acceptance.json](../../results/coding-acceptance.json)):

| Cell (`T=0.7`, cold nonce, `--vision` ON) | Measured (`03e39d5c`) | Silicon Roof (`2× R9700`) | % of roof |
|---|---:|---:|---:|
| BB 0.6.1 `B=1` Combined Decode (`5×8` cat) | **`234.5 tok/s`** (TTFT `33.5–33.8 ms` raw / `61 ms` BB; 1%-low `90.1 t/s`) | `413.3–507.2 tok/s` | `46.2–56.7%` |
| BB 0.6.1 Decode `code` / `chat` / `json` / `math` | **`240.3` / `215.3` / `252.2` / `252.4 tok/s`** | `413.3–507.2 tok/s` | `47.4–52.1%` |
| BB 0.6.1 Prefill `8K` / `32K` / `64K` / `128K` / `250K` | **`11,338.6` / `11,984.1` / `11,852.0` (`12,053.0` hot) / `3,127.2` / `1,500.7 tok/s`** | `48,700–52,013 tok/s` | `3.1–23.6%` |
| BB 0.6.1 Concurrency `x1 / x2 / x4 / x8 / x16` (`16/16` OK) | **`231.0 / 335.9 / 415.7 / 584.3 / 654.5 tok/s`** | `1,445 tok/s` (`x16`) | `45.3%` (`x16`) |

<!-- recipe:results:start -->
_No signed `recipe` CLI receipts yet — see verified `03e39d5c` BetterBench 0.6.1 and coding-acceptance receipts in [../../results/bb_03e39d5c.json](../../results/bb_03e39d5c.json) and [../../results/coding-acceptance.json](../../results/coding-acceptance.json) above._
<!-- recipe:results:end -->

## Configuration Highlights

- **Engine pin (`[engine.hip]`):** Upstream `ashhart/TensorFold` `afc940ec789cfa6236a10f82cd3294696c1c44dd` + 18 patches (`patches/` -> `engine/patches/`), `git am` replay-verified to tree `5161aaf7c28d24f029a4e4402e0b92224e91e520` (`03e39d5c` + `0015`-`0018`, Waves 1–47 roofline kernels + 2-stream DAG overlap + single-graph auto-continue + Tekken v15 OpenAI tool calling + uniform 512K multi-slot NVMe KV + fair scheduler + prefix reuse + `/metrics`; `0001`-`0014` verified live with BetterBench `0.6.1` and 4/4 Gates A–D in [../../results/coding-acceptance.json](../../results/coding-acceptance.json)), building `mistral5-hip-server`, `mistral5-verify`, and `71` `gfx1201` `.hsaco` code objects (`build_kernels.sh`, `-Doptimize=ReleaseFast`).
- **Hardware profile:** `r9700x2` ([../../hardware/r9700x2.toml](../../hardware/r9700x2.toml)), `300 W / 0 mV` stock board cap per card, `ROCR_VISIBLE_DEVICES=0,1` (hides any 2 GiB iGPU), verified single-card `gfx1201` roofline receipt (`631.9 GB/s` DRAM, `7,498.4 GB/s` L2, `380.0 TFLOPS` FP8, `165.0 TFLOPS` BF16; scaled 2× by `recipe roofline` for `tp = 2`).
- **All-VRAM EXL3-INT8 pack & custom pack compatibility:** Pins `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`, `39.88 GiB` stored, `config/kusuriya-3.25bpw.sha256`) while remaining compatible with custom `mistral5-exl3-v1` packs (`<= 44.5 GiB`, `config/pack.sha256`) and MXFP4+Int8W32 checkpoints. Zero host-RAM expert tiering (`placement=vram`).
- **Verified HIP runtime policy & prompt cache:** `TF_POLICY="kv=nvme,placement=vram,mtp_batch_depth=2,dag_overlap=on,auto_continue=on"`, `--prompt-cache-gib 15`, `--prompt-cache-disk prompt-cache` (`128 GiB` NVMe pool, verified `2K..250K` 21/21 OK and Gate C hot/cold NVMe KV parity), stock `300 W / 0 mV` clocks, and `xgrammar v0.2.8` structured outputs.
- **Canonical BetterBench 0.6.1:** `passes = 20`, `warmup = 3`, `concurrency = [1, 2, 4, 8, 16]` (`48` requests/level), `prefill_depths = [2000, 8000, 16000, 32000, 64000, 128000, 250000]` (`8` runs / `2` warmup) matching BetterBench `default.json` + `deep_prefill.json`.
- **Pixtral vision (ON by default):** Enabled in `[profile.default]` (`--vision --vision-endpoint 127.0.0.1:18950`) via [../../scripts/vision/pixtral_sidecar.py](../../scripts/vision/pixtral_sidecar.py) (`--device cpu`, `dim = 3072`, `0.00 GiB` steady-state GPU VRAM; verified live `64×64` red PNG -> `'Red'`).
- **Sampling & speculation:** Native 1-layer MoE+DSA MTP (`--mtp-depth 3 --mtp-head-bits 4`, `mtp_batch_depth=2`), static HIP graphs with 2-stream `dag_overlap=on` and `auto_continue=on`, Mistral recommended sampling (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`), and deterministic greedy (`T = 0`) gates.
