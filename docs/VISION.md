# Pixtral 30-Layer Vision Sidecar (Mistral 5 Nano)

`scripts/vision/pixtral_sidecar.py` provides out-of-VRAM, on-demand multimodal image encoding for `mistralai/NemoChonk-Nano-95B-A7B-Preview` under Apache-2.0.

## Why a CPU-Default Sidecar?

The NemoChonk-Nano Pixtral vision tower + patch merger + adapter totals **`1.670B` parameters (`3.110 GiB` BF16)** across `276` checkpoint tensors. Keeping it permanently resident on both TP2 ranks consumes `6.22 GiB` combined VRAM (`3.11 GiB/card`), crowding out the 500K FP8 KV pool and multi-stream (`x16`) headroom. Running the encoder on demand on CPU (`--device cpu`, default) with `--idle-unload-s 300` keeps **steady-state GPU VRAM overhead at `0 GiB`** while keeping image/vision **ON by default** (`modalities = ["text", "image"]`, `--vision`). Operators with spare VRAM may opt into `--device cuda` (PyTorch ROCm/HIP).

## Exact Checkpoint Specification (`params.json`)

- **Backbone (`vision_encoder.*`):** `30` ViT layers, `hidden_size = 2048`, `intermediate_size = 6144` (SwiGLU `w1`/`w2`/`w3`), `16` attention heads (`head_dim = 128`), 2D RoPE (`rope_theta = 10000.0`), `patch_conv [2048, 3, 14, 14]` (`patch_size = 14`), `ln_pre` RMSNorm (`eps = 1e-5`), `max_image_size = 1540`.
- **Pre-projector norm:** `pre_mm_projector_norm.weight [2048]` (RMSNorm `eps = 1e-5`).
- **Spatial patch merger:** `spatial_merge_size = 2` (`2×2` patches concatenated to `8192`) → `patch_merger.merging_layer.weight [2048, 8192]` (no bias).
- **Vision-language adapter (Nano `dim = 3072`):** `vision_language_adapter.w_in.weight [3072, 2048]` → `GELU(approximate="tanh")` → `vision_language_adapter.w_out.weight [3072, 3072]` (`adapter_bias = false`), outputting BF16 `[rows, 3072]` embeddings matching the Nano LLM hidden dimension `dim = 3072` (also reads `dim` dynamically from `params.json`).
- **Precision note:** Pixtral weights MUST remain `BF16` (not `FP16`) to avoid overflow in deep ViT layers.
- **Token IDs & layout:**
  - `image_token_id = 10` (`[IMG]`)
  - `image_break_token_id = 12` (`[IMG_BREAK]`)
  - `image_end_token_id = 13` (`[IMG_END]`)
  - For merged grid `(n_llm_h, n_llm_w)`: `([IMG] * n_llm_w + [IMG_BREAK]) * (n_llm_h - 1) + [IMG] * n_llm_w + [IMG_END]`, yielding exactly `rows = n_llm_h * n_llm_w` visual embedding slots.

## Weight Loading Order

`pixtral_sidecar.py` reads `<model>/params.json` and loads the `276` vision tensors lazily on first request (or at startup with `--preload`) from `--model` first, then optional `--vision-model` (useful when serving text+MTP bring-up packs such as `kusuriya-labs` `3.25bpw` alongside a separate `vision.safetensors` or base checkpoint):
1. `<dir>/vision.safetensors` (recommended standalone split file for quantized packs), else
2. `<dir>/model.safetensors.index.json` or `<dir>/consolidated.safetensors.index.json` (reads only shards referenced by vision keys), else
3. `<dir>/consolidated.safetensors`.

## Wire Protocol (TCP, Little-Endian Binary Framing)

- **Request:** `u32_le header_len` + UTF-8 JSON `{"images": [{"data": "<base64>"}, ...], "max_rows": N}`
  - Inline base64 payloads only (`data`, `source.data`, or `data:*;base64,*`); remote URL fetching and SSRF validation remain in the HTTP frontend.
- **Reply:** `u32_le header_len` + UTF-8 JSON + `u64_le blob_len` + concatenated BF16 `[rows, 3072]` bytes in image order.
  - Success header: `{"ok": true, "images": [{"rows": R, "dim": 3072, "hash": H, "grid": [vh, vw, lh, lw], "ms": T, "bytes": B}, ...]}`
  - Error header: `{"ok": false, "error": "...", "code"?: "too_many_rows"}` with `blob_len = 0`.
- **Caching & lifecycle:** Bounded in-memory LRU cache (`--cache-entries 128`, `--cache-mib 1024`, env `TF_VISION_CACHE_ENTRIES` / `TF_VISION_CACHE_MIB`), single persistent worker thread, and `--idle-unload-s` automatic weight release.

## Running Locally

```sh
python3 scripts/vision/pixtral_sidecar.py \
    --model /path/to/mistral5-nano-pack \
    --host 127.0.0.1 \
    --port 18950 \
    --device cpu \
    --idle-unload-s 300
```
