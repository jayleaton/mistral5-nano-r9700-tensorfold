# TensorFold HIP (`gfx1201`) Patch Series

This directory holds the finalized 8-patch `git format-patch` series applied cleanly on top of the
pinned upstream `ashhart/TensorFold` `main` commit (`[engine.hip] rev` in `recipes/r9700-x2/recipe.toml`).

- **Base upstream pin (`rev`):** `afc940ec789cfa6236a10f82cd3294696c1c44dd`
- **Patched commit head:** `302b4ca0eba07856597d02b9991fc5647d25556e` (`feat/mistral5-hip-gfx1201-tp2`)
- **Verified patched tree (`tree`):** `3596cedef8c1e9930e96c0359dbc5a24cc56109d` (verified via clean `git am` replay onto `afc940ec`)
- **Compiled HIP artifacts (`gfx1201`):** `29` `.hsaco` code objects built by `zig/kernels/hip/mistral5/build_kernels.sh` (`mistral5_ops`, `mistral5_gemm_moe`, `mistral5_gdp`, `mistral5_mqa`, `mistral5_exl3`, `mistral5_exl3_mul24`, plus `wave1..wave13` P2P VRAM AllReduce, INT8/FP16 WMMA, parallel bucket sort, and batched MTP kernels; 0 spills on Wave 12–13 hot kernels).
- **Pack compatibility:** Auto-detects Kusuriya `3.25bpw` (`EXL3-MUL24` + `Int8W32` + protected BF16), custom `mistral5-exl3-v1` (`EXL3-MUL1` + `Q8_row`/BF16), and native MXFP4 (`60,861` tensors).
- **Verification:** `zig build test-mistral5-host compile-mistral5-hip -Doptimize=ReleaseFast` PASS (`17/17` host test suites), `tools/pr_check.py --base origin/main` PASS (`0 error(s)`, `0` new lean/cycle/cross-family edges, all files `<= 580` lines), `0` `AGPL` references, 3-round adversarial review `APPROVE` (`0` findings on Round 3), and live 2× R9700 canonical BetterBench 0.6.1 parity verified in [`results/BETTERBENCH_302b4ca0.md`](../../results/BETTERBENCH_302b4ca0.md).

## Patch Order

1. `0001-Add-mistral5-Flash-92-layer-family-with-450K-KV-MTP3.patch`
2. `0002-Address-review-EXL3-dense-Q8_row-embed-3-pass-450K-D.patch`
3. `0003-Integrate-mistral5-EXL3-expert-prefill-and-GDP-3-WY-.patch`
4. `0004-mistral5-hip-add-gfx1201-TP2-EP2-EXL3-engine-500K-NV.patch`
5. `0005-mistral5-hip-add-Kusuriya-EXL3-MUL24-Int8W32-support.patch`
6. `0006-mistral5-hip-fix-BF16-router_biases-upload-4x-EXL3-w.patch`
7. `0007-mistral5-hip-gfx1201-TP2-Waves-1-5B-roof-kernels-HIP.patch`
8. `0008-mistral5-gfx1201-TP2-P2P-VRAM-AllReduce-FP16-INT8-WM.patch`
