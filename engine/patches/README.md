# TensorFold HIP (`gfx1201`) Patch Series

This directory holds the finalized 10-patch `git format-patch` series applied cleanly on top of the
pinned upstream `ashhart/TensorFold` `main` commit (`[engine.hip] rev` in `recipes/r9700-x2/recipe.toml`).

- **Base upstream pin (`rev`):** `afc940ec789cfa6236a10f82cd3294696c1c44dd`
- **Patched commit head:** `02a0325e2b5ca789f31356e2f4b22e7cc10fcb57` (`feat/mistral5-hip-gfx1201-tp2`)
- **Verified patched tree (`tree`):** `20acfce84f4762751f14181f96d14ce3754222e3` (verified via clean `git am` replay onto `afc940ec`)
- **Compiled HIP artifacts (`gfx1201`):** `33` `.hsaco` code objects built by `zig/kernels/hip/mistral5/build_kernels.sh` (`mistral5_ops`, `mistral5_gemm_moe`, `mistral5_gdp`, `mistral5_mqa`, `mistral5_exl3`, `mistral5_exl3_mul24`, plus `wave2..wave14` P2P VRAM AllReduce, INT8/FP16 WMMA, parallel bucket sort, batched MTP, and Wave 14A–14C roofline kernels).
- **Tekken v15 OpenAI Tool Calling (`0009`–`0010`):** Corrects Tekken v15 special token IDs (`[AVAILABLE_TOOLS]=5`, `[/AVAILABLE_TOOLS]=6`, `[TOOL_RESULTS]=7`, `[/TOOL_RESULTS]=8`, `[TOOL_CALLS]=9`, `[TOOL_CONTENT]=19`, `[ARGS]=32`, `[CALL_ID]=33`), serializes OpenAI `tools` and multi-turn `assistant.tool_calls` / `tool` results, and streams OpenAI `delta.tool_calls` + `finish_reason: "tool_calls"` via `tool_chat.zig` (`ChatEmitter`), verified live with OpenCode `v2.5.1` (`13/13` structured tool calls including parallel calls and multi-turn file edits).
- **Pack compatibility:** Auto-detects Kusuriya `3.25bpw` (`EXL3-MUL24` + `Int8W32` + protected BF16), custom `mistral5-exl3-v1` (`EXL3-MUL1` + `Q8_row`/BF16), and native MXFP4 (`60,861` tensors).
- **Verification:** `zig build test-mistral5-host compile-mistral5-hip -Doptimize=ReleaseFast` PASS, `tools/pr_check.py --base origin/main` PASS (`0 error(s)`), `0` `AGPL` references, adversarial review `APPROVE`. Canonical BetterBench `0.6.1` parity receipts (`302b4ca0`, patches `0001`–`0008`) are archived in [`results/BETTERBENCH_302b4ca0.md`](../../results/BETTERBENCH_302b4ca0.md).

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
