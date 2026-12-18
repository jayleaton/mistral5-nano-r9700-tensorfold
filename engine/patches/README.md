# TensorFold HIP (`gfx1201`) Patch Series

This directory holds the finalized 6-patch `git format-patch` series applied cleanly on top of the
pinned upstream `ashhart/TensorFold` `main` commit (`[engine.hip] rev` in `recipes/r9700-x2/recipe.toml`).

- **Base upstream pin (`rev`):** `afc940ec789cfa6236a10f82cd3294696c1c44dd`
- **Patched commit head:** `2f042a29ad4e892d107073369147ca755f2266d3`
- **Verified patched tree (`tree`):** `4bb360d2ce6086a34bc1a20280d51fa793f184b6` (verified via clean `git am` replay)
- **Compiled HIP artifacts (`gfx1201`):** 6 `.hsaco` code objects (`mistral5_ops`, `mistral5_gemm_moe`, `mistral5_gdp`, `mistral5_mqa`, `mistral5_exl3`, `mistral5_exl3_mul24`) — 53 exported kernels, 0 VGPR/SGPR spills.
- **Pack compatibility:** Auto-detects both Kusuriya `3.25bpw` (`EXL3-MUL24` + `Int8W32` + protected BF16) and custom `mistral5-exl3-v1` (`EXL3-MUL1` + `Q8_row`/BF16) as well as native MXFP4.
- **Verification:** `zig build test-mistral5-host compile-mistral5-hip` PASS, `tools/pr_check.py --base origin/main` 0 errors, `mistral5-verify` PASS on both Nano MXFP4 (`60,861` tensors) and Kusuriya `3.25bpw` (`120,656` tensors).

## Patch Order

1. `0001-Add-mistral5-Flash-92-layer-family-with-450K-KV-MTP3.patch`
2. `0002-Address-review-EXL3-dense-Q8_row-embed-3-pass-450K-D.patch`
3. `0003-Integrate-mistral5-EXL3-expert-prefill-and-GDP-3-WY-.patch`
4. `0004-mistral5-hip-add-gfx1201-TP2-EP2-EXL3-engine-500K-NV.patch`
5. `0005-mistral5-hip-add-Kusuriya-EXL3-MUL24-Int8W32-support.patch`
6. `0006-mistral5-hip-fix-BF16-router_biases-upload-4x-EXL3-w.patch`
