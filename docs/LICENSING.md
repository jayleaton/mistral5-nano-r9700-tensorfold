# Licensing & Clean-Room Provenance

All code, recipes, scripts, hardware profiles, tests, and documentation in this repository are licensed under the **Apache License, Version 2.0** ([../LICENSE](../LICENSE)).

**Zero `AGPL-3.0-only` code** is included in, linked by, or derived from in this repository.

## Summary of Components & Licenses

| Component | Source | License | Usage / Compliance Requirements |
|---|---|---|---|
| Recipe manifests, scripts, Pixtral sidecar, tests, docs | This repository | Apache-2.0 | Include `LICENSE` and `NOTICE`. |
| Model weights (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) | Hugging Face (`734979ee6f2e51b194a223139ce58b00f7a6dde2`) | **Mistral 5 Ecosystem Open-Weight License** (modified MIT; [../MODEL_LICENSE.md](../MODEL_LICENSE.md)) | Must retain `MODEL_LICENSE.md` and attribution `2026 - Mistral`. Section 2 requires a commercial agreement with Mistral for Model-as-a-Service (MaaS) hosting or organizations exceeding `$1B` aggregate 12-month revenue. Section 3 explicitly exempts internal testing, evaluation, and benchmarking. |
| Reference vLLM model code | `mistral/Mistral5-NemoChonk-Preview` | Apache-2.0 | Clean reference for architecture dimensions, GDP, DSA, and Pixtral layout. |
| TensorFold engine & PRs #10229 / #10355 | `ashhart/TensorFold` | Apache-2.0 | Pinned via `[engine.hip]` `rev` and `tree` in `recipe.toml`; attributed in `NOTICE`. |
| `tensorfold-recipe-kit` | Pinned via `[kit] rev` (`e5a9f1447139b2e7c7671aaa6dc2e7d7b205ec7c`) | Apache-2.0 | Never vendored or copied into this repository. |
| ExLlamaV3 trellis format & Shelf EXL3-INT8 references | `turboderp-org/exllamav3`, `kusuriya-labs/shelf` | MIT | Format compatibility & bit-allocation reference for `exl3-int8`; attributed in `NOTICE`. |
| Radiance RDNA4 `gfx1201` algorithmic references | `StillDeadcode/radiance`, `constantix/radiance-nemochonk` | Apache-2.0 | Clean-room design references (fused AR+wide-res, shortlist draft head, anchor GDP); attributed in `NOTICE`. |
| `llama.cpp` NemoChonk & GDP replay references | `ggml-org/llama.cpp` (#35028, #35052, #35025) | MIT | Numerics / chat-template / rollback reference; attributed in `NOTICE`. |
| `xgrammar` addon (`v0.2.8`) | `mlc-ai/xgrammar` | Apache-2.0 | Structured output & required tool calls addon in `recipe.toml`. |
| Kusuriya `3.25bpw` EXL3-INT8 bring-up weights | `kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8` (`791d8242d4a87ee782be21033d3b712e08f8886c`) | Mistral 5 Ecosystem Open-Weight License (`2026 - Mistral`) | Derivative of `mistralai/NemoChonk-Nano-95B-A7B-Preview`; retain `MODEL_LICENSE.md` and `NOTICE`. |
