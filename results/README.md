# Verified Benchmark Receipts

This directory contains verbatim canonical BetterBench `0.6.1` benchmark receipts from live **2× AMD Radeon AI PRO R9700** (`gfx1201`, TP2, `300 W` stock, PCIe Gen5 x8/x8, `comm=P2P-VRAM`) runs on TensorFold HIP engine commit `302b4ca0eba07856597d02b9991fc5647d25556e` (`bench/bb-config.json`, `T=0.7`, cold nonce, all production features ON: `--context 512000`, `kv=nvme`, `--vision-endpoint 127.0.0.1:18950`, `--mtp-depth 3`, `--mtp-shortlist 49152`).

## Committed Artifacts (`302b4ca0`)

- [`BETTERBENCH_302b4ca0.md`](BETTERBENCH_302b4ca0.md) — Verbatim BetterBench 0.6.1 parity report + live feature verification gates (greedy math, Pixtral CPU vision, 16K needle, 512K 3-tier NVMe KV disk spill & reload).
- [`bb_302b4ca0_decode.json`](bb_302b4ca0_decode.json) / [`bb_302b4ca0_decode.html`](bb_302b4ca0_decode.html) — Single-stream decode (`8` categories × `20` measured passes + `3` warmup = `160/160` OK; `152.3 tok/s` weighted combined, TTFT p50 `75.0 ms`).
- [`bb_302b4ca0_prefill.json`](bb_302b4ca0_prefill.json) / [`bb_302b4ca0_prefill.html`](bb_302b4ca0_prefill.html) — Cold prefill sweep (`2K`–`128K`, `8` runs + `2` warmup/depth; `6,227.4 tok/s` @ `8K`, `6,031.8 tok/s` @ `64K`, `5,951.0 tok/s` @ `128K`).
- [`bb_302b4ca0_conc.json`](bb_302b4ca0_conc.json) / [`bb_302b4ca0_conc.html`](bb_302b4ca0_conc.html) — Concurrency sweep (`[1, 2, 4, 8, 16]` × `48` requests/level = `240/240` OK; `406.4 tok/s` aggregate at `x16`).

Signed `recipe bench`, `recipe gate`, and `recipe soak` receipts can also be rendered directly into README tables with:

```sh
recipe results results/ --write README.md
recipe results results/ --check README.md
```

No synthetic, mock, or altered measurement numbers are committed to this directory.
