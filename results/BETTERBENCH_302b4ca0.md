# NemoChonk-Nano-95B-A7B — Canonical BetterBench 0.6.1 Parity Report (`302b4ca0`)

- **Engine Commit:** `302b4ca0eba07856597d02b9991fc5647d25556e` (`feat/mistral5-hip-gfx1201-tp2`, base `origin/main` `afc940ec`)
- **Hardware:** `2× AMD Radeon AI PRO R9700` (`gfx1201`, PCIe Gen5 x8/x8, P2P `25.17 GB/s` agg, `ROCR_VISIBLE_DEVICES=0,1`, `28.60 GiB / 31.86 GiB` VRAM per rank, `comm=P2P-VRAM`)
- **Model:** `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`3.25bpw`, `39.88 GiB` + BF16 `vision.safetensors`)
- **Production Launch Flags (ALL ON):** `--tp 2 --devices 0,1 --context 512000 --parallel 16 --vision-endpoint 127.0.0.1:18950 --mtp-depth 3 --mtp-shortlist 49152 --policy exl3_int8=on,kv=nvme,kv_dir=/tmp/m5_kv,kv_host_mib=1536,kv_hot_blocks=2048,graphs=on,shm_ar=on`
- **Harness:** BetterBench `0.6.1`, `bench/bb-config.json`, corpus `v1.0`, `T=0.7`, `top_p=0.95`, `top_k=20`, cold nonce.

---

## 1. Single-Stream Decode (All 8 Categories, 20 Measured Passes + 3 Warmup Each = 160 Runs)

Artifacts: [bb_302b4ca0_decode.json](bb_302b4ca0_decode.json) · [bb_302b4ca0_decode.html](bb_302b4ca0_decode.html)

| Category | Passes | TTFT p50 (ms) | ITL 1% low (t/s) | Decode t/s (med) | ±IQR | CV | `constantix` Bar | Delta |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `chat` | 20 | 77.8 | 61.5 | **139.6** | 12.3 | 9.0% | 137.8 | **+1.8 (+1.3%)** |
| `code` | 20 | 73.6 | 58.5 | **155.1** | 15.6 | 8.2% | 153.5 | **+1.6 (+1.0%)** |
| `file_edit` | 20 | 80.3 | 59.5 | **172.7** | 7.5 | 4.6% | — | — |
| `json` | 20 | 74.5 | 60.0 | **174.9** | 19.9 | 12.1% | 172.0 | **+2.9 (+1.7%)** |
| `math` | 20 | 70.8 | 58.5 | **169.5** | 25.7 | 9.8% | 158.2 | **+11.3 (+7.1%)** |
| `prose` | 20 | 72.9 | 58.0 | **124.0** | 32.7 | 13.5% | — | — |
| `reasoning` | 20 | 74.2 | 58.0 | **135.9** | 35.7 | 18.1% | — | — |
| `summarization` | 20 | 82.2 | 60.7 | **164.9** | 22.0 | 7.8% | — | — |
| **Combined (weighted)** | **160** | **75.0** | **58.9** | **152.3** | — | — | **150.2** | **+2.1 (+1.4%)** |

- **Plain decode (no MTP, `--no-mtp`, greedy code):** **`102.7 tok/s`** vs `constantix` `71.1` (**+44.4%**).

---

## 2. Prompt Processing / Prefill Sweep (8 Measured Runs + 2 Warmup per Depth, Cold Nonce)

Artifacts: [bb_302b4ca0_prefill.json](bb_302b4ca0_prefill.json) · [bb_302b4ca0_prefill.html](bb_302b4ca0_prefill.html)

| Target Depth | Prompt Tokens (med) | TTFT p50 (ms) | PP t/s 1% low | PP t/s median | PP t/s 99% high | `constantix` Bar |
|--:|--:|--:|--:|--:|--:|--:|
| 2,000 | 1,538 | 260.3 | 5,897.9 | **5,930.8** | 5,963.2 | 5,958 (@ 2.3K) |
| 8,000 | 5,990 | 962.1 | 6,214.8 | **6,227.4** | 6,241.4 | — |
| 16,000 | 11,915 | 1,939.8 | 6,136.6 | **6,147.2** | 6,161.8 | — |
| 32,000 | 23,772 | 3,896.9 | 6,086.4 | **6,098.6** | 6,112.9 | — |
| 64,000 | 47,588 | 7,888.4 | 6,026.3 | **6,031.8** | 6,100.1 | 6,032 |
| 128,000 | 95,090 | 15,958.0 | 5,910.3 | **5,951.0** | 5,990.3 | — |

*(250,000 skipped under `--max-model-len 131072` hot-VRAM sweep; 3-tier NVMe KV disk spill + reload verified separately below.)*

---

## 3. Concurrency Sweep (`[1, 2, 4, 8, 16]` × 48 Requests/Level = 240/240 OK)

Artifacts: [bb_302b4ca0_conc.json](bb_302b4ca0_conc.json) · [bb_302b4ca0_conc.html](bb_302b4ca0_conc.html)

| Level | ok/req | Aggregate t/s | TTFT p50 (ms) | TTFT p99 (ms) | Per-req Decode t/s (med) |
|--:|--:|--:|--:|--:|--:|
| 1 | 48/48 | **146.0** | 74.3 | 90.7 | 162.6 |
| 2 | 48/48 | **215.5** | 90.2 | 144.2 | 115.2 |
| 4 | 48/48 | **274.3** | 103.1 | 275.2 | 74.7 |
| 8 | 48/48 | **368.7** | 124.3 | 517.4 | 51.0 |
| 16 | 48/48 | **406.4** | 187.2 | 989.6 | 30.3 |

---

## 4. End-to-End Production Feature Receipts (`302b4ca0`)

- **Greedy Math (`17 * 23`):** `exact391=True` (`pt=17, ct=32, wall=0.266s`).
- **Live Pixtral Vision (`--vision-endpoint 127.0.0.1:18950`, CPU sidecar, `0.00 GiB` GPU VRAM):** `64×64` solid red PNG -> `red=True` (`pt=27, ct=31, wall=0.234s`, `"Should inspect image: appears solid red. I'll respond Red."`).
- **16K Needle (Hot VRAM):** `pt=17445, ttft=2.754s (6,334.4 tok/s), needle=True` (`COBALT-7741-PHOENIX`).
- **3-Tier 512K NVMe KV Spill + Reload + Needle Recall (`kv=nvme, kv_host_mib=16, kv_hot_blocks=128` forcing `>9K` tokens through Host LRU -> `O_DIRECT` NVMe disk):** `87 MiB` written to `/tmp/m5_kv_test/tf_ml5_kv_*_0.bin`, `pt=17445, ct=64, needle=True` (`COBALT-7741-PHOENIX`).
