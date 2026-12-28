# TensorFold HIP (`gfx1201`) Patch Series

This directory holds the 20-patch `git format-patch` series applied cleanly on top of the
pinned upstream `ashhart/TensorFold` `main` commit (`[engine.hip] rev` in `recipes/r9700-x2/recipe.toml`).

- **Base upstream pin (`rev`):** `afc940ec789cfa6236a10f82cd3294696c1c44dd`
- **Patched commit head:** `03e39d5c786fc633df67510ccac8ac49f8b6f625` (`feat/mistral5-hip-gfx1201-tp2`, `0001`-`0014`)
- **Verified patched tree (`tree`):** `b9625a59d0823e405cb212159d323f4b146ea706` for all 20 patches, `d0777b37286c85769a738ca8eba4cfb852c03e3c` for `0001`-`0014` (both verified via clean `git am` replay onto `afc940ec`; the second is byte-for-byte identical to `03e39d5c^{tree}` `f608e3ae49d128e7ab743789bb1fa343c3509b8c` on all code and build files, differing only by the 1-line `hip_metrics.zig` doc-comment hygiene scrub in `0012`)
- **Compiled HIP artifacts (`gfx1201`):** `71` `.hsaco` code objects built by `zig/kernels/hip/mistral5/build_kernels.sh` (`mistral5_ops`, `mistral5_gemm_moe`, `mistral5_gdp`, `mistral5_mqa`, `mistral5_exl3`, `mistral5_exl3_mul24`, plus `wave2..wave45` RDNA4 FP8/INT8/MXFP4/EXL3 WMMA, P2P VRAM AllReduce, GDP/MQA/DSA prefill & decode fusions, and adaptive batched MTP kernels).
- **Tekken v15 OpenAI Tool Calling (`0009`–`0010`):** Corrects Tekken v15 special token IDs (`[AVAILABLE_TOOLS]=5`, `[/AVAILABLE_TOOLS]=6`, `[TOOL_RESULTS]=7`, `[/TOOL_RESULTS]=8`, `[TOOL_CALLS]=9`, `[TOOL_CONTENT]=19`, `[ARGS]=32`, `[CALL_ID]=33`), serializes OpenAI `tools` and multi-turn `assistant.tool_calls` / `tool` results, and streams OpenAI `delta.tool_calls` + `finish_reason: "tool_calls"` via `tool_chat.zig` (`ChatEmitter`).
- **Uniform 512K Multi-Slot, Fast Tiered NVMe KV, Fair Scheduling & `/metrics` (`0011`–`0013`):** Capacity-aware multi-slot hot KV tiering, uniform 512K context across all concurrent slots (`Slot 0` + `Slot 1+`), fast tiered KV/indexer DMA, fair interleaved scheduler, prefix-cache reuse with busy-slot guard in `acquireSlot`, and Prometheus `GET /metrics` (`tensorfold:*`) + `/health` counters.
- **Waves 15–47 Roofline Kernels, 2-Stream DAG Overlap, Auto-Continue & Adaptive MTP (`0014`):** Full RDNA4 `gfx1201` roofline overhaul (71 `.hsaco` objects) adding FP8/INT8/MXFP4/EXL3 WMMA prefill/decode, single-graph Draft+Verify with `auto_continue=on`, 2-stream `dag_overlap=on`, decoupled `mtp_batch_depth=2` + 4-bit MTP head (`--mtp-head-bits 4`), exact P2P FP8 AllReduce, and `0`-copy staging — verified live on 2× R9700 (`300 W / 0 mV`, `--vision` ON) in [`results/bb_03e39d5c.json`](../../results/bb_03e39d5c.json) (`234.5 tok/s` B=1 combined, `11,852.0 tok/s` 64K prefill, `654.5 tok/s` @ x16) and [`results/coding-acceptance.json`](../../results/coding-acceptance.json) (`4/4` gates PASS in `14.1 s`).
- **Pack compatibility:** Auto-detects Kusuriya `3.25bpw` (`EXL3-MUL24` + `Int8W32` + protected BF16), custom `mistral5-exl3-v1` (`EXL3-MUL1` + `Q8_row`/BF16), and native MXFP4 (`60,861` tensors).
- **Verification:** `zig build test-mistral5-host compile-mistral5-hip -Doptimize=ReleaseFast` PASS, `0` `AGPL` references, clean `git am` replay verified to tree `d0777b37286c85769a738ca8eba4cfb852c03e3c` (`0001`-`0014`).

- **Int8 WMMA races (`0015`, `0016`):** Double-buffers the weight/input scales of `w28_i8_wmma_body` (wave 24/25/26 int8 kernels), and restores the barrier its 9..16 row variants need before `smem.q` overwrites `smem.part`. The series then replays to tree `b9625a59d0823e405cb212159d323f4b146ea706`; the receipts above were measured on `0001`-`0014` (tree `d0777b37`).
- **Request `seed` (`0017`):** A request with an integer `seed` draws from its own generator, so the same request repeats. Without one, nothing changes.
- **Sparse attention race (`0018`):** `tf_ml5_w15_sparse_mqa_prefill_fp8_wmma` no longer clears query scales that other waves have already stored.
- **Index-ordered DSA top-k (`0019`):** The indexer top-k kernels return positions in index order and settle ties at the cut-off by index, so the list is the same on every run.
- **Pinned uploads (`0020`):** Host memory above 64 KiB is uploaded through one pinned 16 MiB buffer, so no source pages stay registered with the GPU after the load. The buffer is freed once the weights are loaded.

## Patch Order

1. `0001-Add-mistral5-Flash-92-layer-family-with-450K-KV-MTP3.patch`
2. `0002-Address-review-EXL3-dense-Q8_row-embed-3-pass-450K-D.patch`
3. `0003-Integrate-mistral5-EXL3-expert-prefill-and-GDP-3-WY-.patch`
4. `0004-mistral5-hip-add-gfx1201-TP2-EP2-EXL3-engine-500K-NV.patch`
5. `0005-mistral5-hip-add-Kusuriya-EXL3-MUL24-Int8W32-support.patch`
6. `0006-mistral5-hip-fix-BF16-router_biases-upload-4x-EXL3-w.patch`
7. `0007-mistral5-hip-gfx1201-TP2-Waves-1-5B-roof-kernels-HIP.patch`
8. `0008-mistral5-gfx1201-TP2-P2P-VRAM-AllReduce-FP16-INT8-WM.patch`
9. `0009-mistral5-Wave-14-roofline-HIP-kernels-P2P-MTP-chain-.patch`
10. `0010-mistral5-harden-Tekken-v15-tool_chat-streaming-and-J.patch`
11. `0011-mistral5-capacity-aware-multi-slot-hot-KV-tiering-an.patch`
12. `0012-mistral5-hip-uniform-512K-slots-fast-tiered-KV-idx-D.patch`
13. `0013-mistral5-hip-guard-busy-slots-when-reading-prefix-ca.patch`
14. `0014-mistral5-hip-Waves-15-47-gfx1201-roofline-kernels-DA.patch`
15. `0015-mistral5-hip-double-buffer-the-scales-of-the-w28-int.patch`
16. `0016-mistral5-hip-m16-int8-WMMA-wait-before-smem.q-overwr.patch`
17. `0017-mistral5-hip-honour-the-request-s-seed.patch`
18. `0018-mistral5-hip-sparse-MQA-prefill-do-not-clear-q-scale.patch`
19. `0019-mistral5-hip-emit-the-DSA-top-k-in-index-order-with-.patch`
20. `0020-mistral5-hip-upload-weights-through-one-pinned-buffe.patch`
