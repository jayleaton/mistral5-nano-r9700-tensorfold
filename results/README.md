# Verified Benchmark Receipts

This directory contains verbatim BetterBench `0.6.1` and coding-workflow acceptance receipts from live **2× AMD Radeon AI PRO R9700** (`gfx1201`, TP2, `300 W / 0 mV` stock, PCIe Gen5 x8/x8, `comm=P2P-VRAM`) runs.

## Current Release Artifacts (`03e39d5c`, Stock `300 W / 0 mV`, `--vision` ON)

Serving flags: `--tp 2 --context 512000 --parallel 16 --mtp-depth 3 --mtp-head-bits 4 --policy kv=nvme,placement=vram,mtp_batch_depth=2,dag_overlap=on,auto_continue=on` with Pixtral CPU vision sidecar (`0.00 GiB` GPU VRAM).

- [`bb_03e39d5c.json`](bb_03e39d5c.json) — BetterBench `0.6.1` full run (`T=0.7`, cold nonce):
  - **TTFT p50:** `33.5–33.8 ms` raw / `61 ms` BetterBench `0.6.1`.
  - **`B=1` Combined Decode (`5×8` categories = `40/40` OK):** **`234.5 tok/s`** (`90.1 t/s` 1%-low ITL = `11.1 ms`; `chat 215.3`, `code 240.3`, `file_edit 257.9`, `json 252.2`, `math 252.4`, `prose 188.6`, `reasoning 223.0`, `summarization 259.0`).
  - **Prefill (`2K..250K`, `21/21` OK):** `2K 9,150.6`, `8K 11,338.6`, `16K 11,963.0`, `32K 11,984.1`, **`64K 11,852.0 tok/s`** (`47,497` tok; `12,053.0 tok/s` hot), `128K 3,127.2`, `250K 1,500.7 tok/s` (NVMe KV).
  - **Concurrency (`16/16` OK per level, `80/80` total):** `x1 231.0`, `x2 335.9`, `x4 415.7`, **`x8 584.3`** (`88.4`/req, TTFT `136.4 / 137.6 ms`), **`x16 654.5 tok/s`** (`66.3`/req, TTFT `269.3 / 270.1 ms`).
  - **Vision:** `64×64` red PNG -> `'Red'`, `0.00 GiB` GPU VRAM.
- [`coding-acceptance.json`](coding-acceptance.json) — Live Coding-Workflow Acceptance Gates A–D (`verdict=PASS`, `mock=false`, **`14.1 s`** total):
  - Gate A (`tool_calling`): `1.45 s`, single + parallel (`2`) tool calls + `role=tool` round-trip PASS.
  - Gate B (`multi_chat`): `6.42 s`, `2/2` concurrent `20.4K`-token slots recalled needles, **`75.68 tok/s`** interleaved decode, disconnect recovery OK.
  - Gate C (`nvme_kv`): `6.21 s`, hot `12,143.6 tok/s` prefill / `192.8 tok/s` decode, forced-cold `12,202.9 tok/s` prefill / `181.0 tok/s` decode.
  - Gate D (`observability`): `/health`, `/v1/models`, and `6` `tensorfold:` Prometheus series on `/metrics`.

## Archived Earlier Baseline (`302b4ca0`)

- [`BETTERBENCH_302b4ca0.md`](BETTERBENCH_302b4ca0.md) — Earlier `302b4ca0` BetterBench `0.6.1` parity report (`152.3 tok/s` B=1 combined, `6,031.8 tok/s` 64K prefill, `406.4 tok/s` @ x16).
- [`bb_302b4ca0_decode.json`](bb_302b4ca0_decode.json) / [`bb_302b4ca0_decode.html`](bb_302b4ca0_decode.html)
- [`bb_302b4ca0_prefill.json`](bb_302b4ca0_prefill.json) / [`bb_302b4ca0_prefill.html`](bb_302b4ca0_prefill.html)
- [`bb_302b4ca0_conc.json`](bb_302b4ca0_conc.json) / [`bb_302b4ca0_conc.html`](bb_302b4ca0_conc.html)

Signed `recipe bench`, `recipe gate`, and `recipe soak` receipts can also be rendered directly into README tables with:

```sh
recipe results results/ --write README.md
recipe results results/ --check README.md
```

No synthetic, mock, or altered measurement numbers are committed to this directory.
