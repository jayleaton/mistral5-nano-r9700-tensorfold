#!/usr/bin/env python3
"""On-demand Pixtral 30-layer vision encoder sidecar for Mistral 5 Nano (Apache-2.0).

Defaults to CPU execution (`--device cpu`) so steady-state GPU VRAM usage is 0 GiB on
dual-R9700 (63.72 GiB TP2) hosts. Optional `--device cuda` enables ROCm/HIP or CUDA GPU
execution when VRAM headroom permits.

Matches the exact `mistralai/NemoChonk-Nano-95B-A7B-Preview` `params.json`
`vision_encoder` specification (and reads `dim` dynamically for any Mistral 5 size):
  - 30 ViT layers, hidden_size=2048, intermediate_size=6144, 16 heads (head_dim=128)
  - patch_size=14, max_image_size=1540, spatial_merge_size=2, rope_theta=10000.0
  - SwiGLU MLP (w1, w2, w3), RMSNorm (eps=1e-5) for ln_pre, attention_norm, ffn_norm,
    and pre_mm_projector_norm
  - patch_merger.merging_layer [2048, 8192] (2x2 spatial merge -> 2048)
  - vision_language_adapter.w_in [3072, 2048] + GELU(approximate="tanh") +
    vision_language_adapter.w_out [3072, 3072] (no adapter bias)
  - Token IDs: image_token_id=10, image_break_token_id=12, image_end_token_id=13

Protocol (TCP, little-endian binary framing):
  request = u32 len + JSON {"images": [{"data": "<b64>"}, ...], "max_rows": N}
  reply   = u32 len + JSON {"ok": bool, "error"?: str, "code"?: str,
                            "images"?: [{rows, hash, grid, dim, ms, bytes}]}
            + u64 len + concatenated BF16 [rows, dim] bytes in image order.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import gc
import hashlib
import io
import json
import math
import os
import socketserver
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CACHE_ENTRIES = 128
DEFAULT_CACHE_MIB = 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_RPC_HEADER_BYTES = 256 << 20
IMAGENET_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGENET_STD = (0.26862954, 0.26130258, 0.27577711)
VISION_TENSOR_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


@dataclass(frozen=True)
class PixtralConfig:
    """Exact NemoChonk-Nano Pixtral vision encoder + adapter parameters."""

    num_hidden_layers: int = 30
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_attention_heads: int = 16
    patch_size: int = 14
    num_channels: int = 3
    image_size: int = 1540
    max_image_size: int = 1540
    spatial_merge_size: int = 2
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    text_hidden_size: int = 3072
    add_pre_mm_projector_layer_norm: bool = True
    adapter_bias: bool = False
    projector_gelu_tanh_approximate: bool = True
    mm_projector_id: str = "patch_merge"
    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def merge_unit_px(self) -> int:
        return self.patch_size * self.spatial_merge_size

    @property
    def merger_in_dim(self) -> int:
        return self.hidden_size * self.spatial_merge_size * self.spatial_merge_size

    @property
    def max_patches_per_side(self) -> int:
        return self.max_image_size // self.patch_size

    @property
    def max_merged_per_side(self) -> int:
        return self.max_patches_per_side // self.spatial_merge_size

    @property
    def max_rows_per_image(self) -> int:
        side = self.max_merged_per_side
        return side * side


class TooManyRows(ValueError):
    """Total visual rows across the request exceed the configured cap."""


def load_pixtral_config(model_dir: str | Path) -> PixtralConfig:
    """Load Pixtral vision config from `<model_dir>/params.json` (with NemoChonk-Nano defaults)."""
    params_path = Path(model_dir) / "params.json"
    if not params_path.is_file():
        return PixtralConfig()
    data = json.loads(params_path.read_text(encoding="utf-8"))
    ve = data.get("vision_encoder") or {}
    cfg = PixtralConfig(
        num_hidden_layers=int(ve.get("num_hidden_layers", 30)),
        hidden_size=int(ve.get("hidden_size", 2048)),
        intermediate_size=int(ve.get("intermediate_size", 6144)),
        num_attention_heads=int(ve.get("num_attention_heads", 16)),
        patch_size=int(ve.get("patch_size", 14)),
        num_channels=int(ve.get("num_channels", 3)),
        image_size=int(ve.get("image_size", 1540)),
        max_image_size=int(ve.get("max_image_size", ve.get("image_size", 1540))),
        spatial_merge_size=int(ve.get("spatial_merge_size", 2)),
        rope_theta=float(ve.get("rope_theta", 10000.0)),
        norm_eps=float(data.get("norm_eps", 1e-5)),
        text_hidden_size=int(data.get("dim", 3072)),
        add_pre_mm_projector_layer_norm=bool(ve.get("add_pre_mm_projector_layer_norm", True)),
        adapter_bias=bool(ve.get("adapter_bias", False)),
        projector_gelu_tanh_approximate=bool(ve.get("projector_gelu_tanh_approximate", True)),
        mm_projector_id=str(ve.get("mm_projector_id", "patch_merge")),
        image_token_id=int(ve.get("image_token_id", 10)),
        image_break_token_id=int(ve.get("image_break_token_id", 12)),
        image_end_token_id=int(ve.get("image_end_token_id", 13)),
    )
    if cfg.num_hidden_layers <= 0 or cfg.hidden_size % cfg.num_attention_heads != 0:
        raise ValueError("invalid vision_encoder geometry in params.json")
    if cfg.spatial_merge_size < 1 or cfg.patch_size < 1:
        raise ValueError("patch_size and spatial_merge_size must be positive")
    return cfg


def expected_tensor_shapes(cfg: PixtralConfig) -> dict[str, tuple[int, ...]]:
    """Exact checkpoint tensor names and shapes expected for Pixtral + patch_merge + adapter."""
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    shapes: dict[str, tuple[int, ...]] = {
        "vision_encoder.patch_conv.weight": (h, cfg.num_channels, cfg.patch_size, cfg.patch_size),
        "vision_encoder.ln_pre.weight": (h,),
    }
    for i in range(cfg.num_hidden_layers):
        prefix = f"vision_encoder.transformer.layers.{i}"
        shapes[f"{prefix}.attention_norm.weight"] = (h,)
        for proj in ("wq", "wk", "wv", "wo"):
            shapes[f"{prefix}.attention.{proj}.weight"] = (h, h)
        shapes[f"{prefix}.ffn_norm.weight"] = (h,)
        shapes[f"{prefix}.feed_forward.w1.weight"] = (inter, h)
        shapes[f"{prefix}.feed_forward.w2.weight"] = (h, inter)
        shapes[f"{prefix}.feed_forward.w3.weight"] = (inter, h)
    if cfg.add_pre_mm_projector_layer_norm:
        shapes["pre_mm_projector_norm.weight"] = (h,)
    shapes["patch_merger.merging_layer.weight"] = (h, cfg.merger_in_dim)
    shapes["vision_language_adapter.w_in.weight"] = (cfg.text_hidden_size, h)
    shapes["vision_language_adapter.w_out.weight"] = (cfg.text_hidden_size, cfg.text_hidden_size)
    return shapes


def compute_image_grid(
    width: int,
    height: int,
    cfg: PixtralConfig,
    max_rows: int | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Compute resized pixel size and patch/merged grids for an image of (width, height).

    Returns `(resized_w, resized_h, n_vit_h, n_vit_w, n_llm_h, n_llm_w)`.
    Ensures dimensions are positive multiples of `patch_size * spatial_merge_size` (28 px),
    respecting `max_image_size` (1540 px) and an optional per-image `max_rows` budget.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image dimensions: {width}x{height}")
    unit = cfg.merge_unit_px
    max_side = (cfg.max_image_size // unit) * unit
    scale = min(1.0, max_side / max(width, height))
    scaled_w = max(unit, int(math.ceil((width * scale) / unit)) * unit)
    scaled_h = max(unit, int(math.ceil((height * scale) / unit)) * unit)
    scaled_w = min(scaled_w, max_side)
    scaled_h = min(scaled_h, max_side)

    n_llm_w = max(1, scaled_w // unit)
    n_llm_h = max(1, scaled_h // unit)

    if max_rows is not None:
        if max_rows < 1:
            raise TooManyRows("visual-token budget too small for an image (minimum 1 row)")
        if n_llm_h * n_llm_w > max_rows:
            factor = math.sqrt(max_rows / float(n_llm_h * n_llm_w))
            n_llm_w = max(1, int(math.floor(n_llm_w * factor)))
            n_llm_h = max(1, int(math.floor(n_llm_h * factor)))
            while n_llm_h * n_llm_w > max_rows:
                if n_llm_w >= n_llm_h and n_llm_w > 1:
                    n_llm_w -= 1
                elif n_llm_h > 1:
                    n_llm_h -= 1
                else:
                    break

    resized_w = n_llm_w * unit
    resized_h = n_llm_h * unit
    n_vit_w = n_llm_w * cfg.spatial_merge_size
    n_vit_h = n_llm_h * cfg.spatial_merge_size
    return resized_w, resized_h, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def build_token_layout(n_llm_h: int, n_llm_w: int, cfg: PixtralConfig) -> list[int]:
    """Build Pixtral prompt token sequence for a merged `(n_llm_h, n_llm_w)` grid.

    Layout: `([IMG] * n_llm_w + [IMG_BREAK]) * (n_llm_h - 1) + [IMG] * n_llm_w + [IMG_END]`
    with exact `n_llm_h * n_llm_w` occurrences of `image_token_id` (10).
    """
    if n_llm_h < 1 or n_llm_w < 1:
        raise ValueError(f"invalid merged grid: {n_llm_h}x{n_llm_w}")
    tokens: list[int] = []
    for row in range(n_llm_h):
        tokens.extend([cfg.image_token_id] * n_llm_w)
        if row < n_llm_h - 1:
            tokens.append(cfg.image_break_token_id)
        else:
            tokens.append(cfg.image_end_token_id)
    return tokens


def decode_image_bytes(record: dict[str, Any], max_bytes: int) -> bytes:
    """Extract raw image bytes from an inline base64 RPC image record."""
    if not isinstance(record, dict):
        raise ValueError("image record must be a JSON object")
    b64: str | None = None
    data = record.get("data")
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        if not 1 <= len(raw) <= max_bytes:
            raise ValueError(f"image must be between 1 and {max_bytes} bytes")
        return raw
    if isinstance(data, str):
        b64 = data
    elif isinstance(record.get("source"), dict) and isinstance(record["source"].get("data"), str):
        b64 = record["source"]["data"]
    elif isinstance(record.get("url"), str):
        url = record["url"]
        if not url.lower().startswith("data:"):
            raise ValueError("sidecar accepts inline base64 payloads only; fetch URLs in the HTTP server")
        header, sep, payload = url.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("data URL must use base64 encoding")
        b64 = payload
    else:
        raise ValueError("image record must contain base64 'data' or a base64 data URL")

    if len(b64) > 4 * ((max_bytes + 2) // 3) + 64:
        raise ValueError(f"image exceeds {max_bytes} bytes")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 image payload") from exc
    if not 1 <= len(raw) <= max_bytes:
        raise ValueError(f"image must be between 1 and {max_bytes} bytes")
    return raw


def probe_image_size(raw: bytes) -> tuple[int, int]:
    """Read (width, height) from PNG/JPEG header or PIL fallback without requiring torch."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return w, h
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        with Image.open(io.BytesIO(raw)) as img:
            return img.size
    except ImportError as exc:
        raise ValueError("unsupported image header and Pillow is not installed") from exc


def row_limit(req: dict[str, Any], default_max: int) -> int:
    limit = default_max
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


def recv_exact(sock: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def encode_request_frame(req: dict[str, Any]) -> bytes:
    payload = json.dumps(req, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(payload)) + payload


def encode_reply_frame(header: dict[str, Any], blob: bytes) -> bytes:
    payload = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(payload)) + payload + struct.pack("<Q", len(blob)) + blob


def read_reply_frame(sock: Any) -> tuple[dict[str, Any], bytes]:
    (hdr_len,) = struct.unpack("<I", recv_exact(sock, 4))
    if hdr_len == 0 or hdr_len > MAX_RPC_HEADER_BYTES:
        raise ValueError(f"invalid reply header length: {hdr_len}")
    header = json.loads(recv_exact(sock, hdr_len).decode("utf-8"))
    (blob_len,) = struct.unpack("<Q", recv_exact(sock, 8))
    blob = recv_exact(sock, blob_len) if blob_len else b""
    return header, blob


def compute_image_hash(grid: tuple[int, int, int, int], rows: int, raw_digest: bytes, blob: bytes) -> int:
    h = hashlib.sha256()
    h.update(b"tf-mistral5-pixtral-v1")
    h.update(struct.pack("<5I", grid[0], grid[1], grid[2], grid[3], rows))
    h.update(raw_digest)
    h.update(blob)
    return int.from_bytes(h.digest()[:8], "little")


class LRUCache:
    """Bounded in-memory LRU cache keyed by `(raw_sha256, row_budget)`."""

    def __init__(self, max_entries: int = DEFAULT_CACHE_ENTRIES, max_mib: int = DEFAULT_CACHE_MIB) -> None:
        self.max_entries = max(0, int(max_entries))
        self.max_bytes = max(0, int(max_mib)) << 20
        self._items: OrderedDict[tuple[bytes, int], tuple[int, list[int], int, bytes]] = OrderedDict()
        self._bytes = 0

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.max_bytes > 0

    @property
    def size(self) -> int:
        return len(self._items)

    @property
    def total_bytes(self) -> int:
        return self._bytes

    def get(self, key: tuple[bytes, int]) -> tuple[int, list[int], int, bytes] | None:
        if not self.enabled:
            return None
        val = self._items.get(key)
        if val is not None:
            self._items.move_to_end(key)
        return val

    def put(self, key: tuple[bytes, int], rows: int, grid: list[int], img_hash: int, blob: bytes) -> None:
        if not self.enabled or len(blob) > self.max_bytes:
            return
        old = self._items.pop(key, None)
        if old is not None:
            self._bytes -= len(old[3])
        self._items[key] = (rows, grid, img_hash, blob)
        self._bytes += len(blob)
        while len(self._items) > self.max_entries or self._bytes > self.max_bytes:
            _, evicted = self._items.popitem(last=False)
            self._bytes -= len(evicted[3])


def _load_vision_state_dict(model_dir: Path, vision_model_dir: Path | None = None) -> dict[str, Any]:
    """Load only Pixtral vision tensors from `vision.safetensors` or a safetensors index.

    Searches `model_dir` first, then optional `vision_model_dir` (e.g. base Mistral checkpoint
    when serving a text+MTP bring-up pack such as Kusuriya 3.25bpw without embedded vision shards).
    """
    from safetensors import safe_open

    search_dirs = [model_dir]
    if vision_model_dir is not None and vision_model_dir != model_dir:
        search_dirs.append(vision_model_dir)

    for root in search_dirs:
        split_file = root / "vision.safetensors"
        sd: dict[str, Any] = {}
        if split_file.is_file():
            with safe_open(str(split_file), framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    if key.startswith(VISION_TENSOR_PREFIXES):
                        sd[key] = fh.get_tensor(key)
            if sd:
                return sd

        for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
            idx_path = root / index_name
            if idx_path.is_file():
                weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
                want = [k for k in weight_map if k.startswith(VISION_TENSOR_PREFIXES)]
                if not want:
                    continue
                for shard_name in sorted({weight_map[k] for k in want}):
                    with safe_open(str(root / shard_name), framework="pt", device="cpu") as fh:
                        for key in want:
                            if weight_map[key] == shard_name:
                                sd[key] = fh.get_tensor(key)
                if sd:
                    return sd

        single = root / "consolidated.safetensors"
        if single.is_file():
            with safe_open(str(single), framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    if key.startswith(VISION_TENSOR_PREFIXES):
                        sd[key] = fh.get_tensor(key)
            if sd:
                return sd

    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(f"no Pixtral vision weights found in: {searched}")


def _build_torch_pixtral(cfg: PixtralConfig, device_str: str):
    """Build the 30-layer Pixtral ViT + pre_mm_projector_norm + patch_merger + adapter in PyTorch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            x_f = x.float()
            inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x_f * inv).to(x.dtype) * self.weight

    def compute_2d_rope(n_vit_h: int, n_vit_w: int, head_dim: int, theta: float, device):
        # Mistral's precompute_freqs_cis_2d: freqs[j] = theta^(-2j / head_dim); rows take the even j, columns the odd j.
        freqs_1d = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        y_pos = torch.arange(n_vit_h, device=device, dtype=torch.float32)
        x_pos = torch.arange(n_vit_w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y_pos, x_pos, indexing="ij")
        freqs_h = torch.outer(grid_y.reshape(-1), freqs_1d[0::2])
        freqs_w = torch.outer(grid_x.reshape(-1), freqs_1d[1::2])
        freqs = torch.cat([freqs_h, freqs_w], dim=-1)
        return torch.cos(freqs), torch.sin(freqs)

    def apply_2d_rope(x, cos, sin):
        # x: [B, H, S, D], cos/sin: [S, D/2]
        x1 = x[..., 0::2].float()
        x2 = x[..., 1::2].float()
        c = cos.unsqueeze(0).unsqueeze(0)
        s = sin.unsqueeze(0).unsqueeze(0)
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        return torch.stack((y1, y2), dim=-1).flatten(-2).to(x.dtype)

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wq = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.wk = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.wv = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.wo = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

        def forward(self, x, cos, sin):
            bsz, seqlen, _ = x.shape
            nh, hd = cfg.num_attention_heads, cfg.head_dim
            q = self.wq(x).view(bsz, seqlen, nh, hd).transpose(1, 2)
            k = self.wk(x).view(bsz, seqlen, nh, hd).transpose(1, 2)
            v = self.wv(x).view(bsz, seqlen, nh, hd).transpose(1, 2)
            q = apply_2d_rope(q, cos, sin)
            k = apply_2d_rope(k, cos, sin)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            return self.wo(out.transpose(1, 2).contiguous().view(bsz, seqlen, cfg.hidden_size))

    class FeedForward(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
            self.w3 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention_norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
            self.attention = Attention()
            self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
            self.feed_forward = FeedForward()

        def forward(self, x, cos, sin):
            x = x + self.attention(self.attention_norm(x), cos, sin)
            x = x + self.feed_forward(self.ffn_norm(x))
            return x

    class Transformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([Layer() for _ in range(cfg.num_hidden_layers)])

    class VisionEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_conv = nn.Conv2d(
                cfg.num_channels,
                cfg.hidden_size,
                kernel_size=cfg.patch_size,
                stride=cfg.patch_size,
                bias=False,
            )
            self.ln_pre = RMSNorm(cfg.hidden_size, cfg.norm_eps)
            self.transformer = Transformer()

    class PatchMerger(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.merging_layer = nn.Linear(cfg.merger_in_dim, cfg.hidden_size, bias=False)

    class Adapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_in = nn.Linear(cfg.hidden_size, cfg.text_hidden_size, bias=cfg.adapter_bias)
            self.w_out = nn.Linear(cfg.text_hidden_size, cfg.text_hidden_size, bias=cfg.adapter_bias)

    class PixtralFullModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_encoder = VisionEncoder()
            self.pre_mm_projector_norm = (
                RMSNorm(cfg.hidden_size, cfg.norm_eps) if cfg.add_pre_mm_projector_layer_norm else None
            )
            self.patch_merger = PatchMerger()
            self.vision_language_adapter = Adapter()

        def forward(self, pixel_values, n_vit_h: int, n_vit_w: int):
            x = self.vision_encoder.patch_conv(pixel_values)
            x = x.flatten(2).transpose(1, 2)
            x = self.vision_encoder.ln_pre(x)
            cos, sin = compute_2d_rope(n_vit_h, n_vit_w, cfg.head_dim, cfg.rope_theta, x.device)
            for layer in self.vision_encoder.transformer.layers:
                x = layer(x, cos, sin)
            if self.pre_mm_projector_norm is not None:
                x = self.pre_mm_projector_norm(x)
            m = cfg.spatial_merge_size
            x = x.view(1, n_vit_h, n_vit_w, cfg.hidden_size)
            x = x.view(1, n_vit_h // m, m, n_vit_w // m, m, cfg.hidden_size)
            # channel-major like F.unfold in Mistral's PatchMerger: [d0p0 d0p1 d0p2 d0p3 d1p0 ...]
            x = x.permute(0, 1, 3, 5, 2, 4).contiguous().view(-1, cfg.merger_in_dim)
            x = self.patch_merger.merging_layer(x)
            approx = "tanh" if cfg.projector_gelu_tanh_approximate else "none"
            x = self.vision_language_adapter.w_out(F.gelu(self.vision_language_adapter.w_in(x), approximate=approx))
            return x.to(torch.bfloat16)

    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = PixtralFullModel().to(torch.device(device_str))
    finally:
        torch.set_default_dtype(prev)
    model.eval()
    return model


class TorchPixtralBackend:
    """Default PyTorch backend (CPU-default; optional CUDA) loading safetensors on demand."""

    def __init__(
        self,
        model_dir: Path,
        cfg: PixtralConfig,
        device: str = "cpu",
        vision_model_dir: Path | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.vision_model_dir = vision_model_dir
        self.cfg = cfg
        self.device_str = device
        self._model = None

    def _empty_cuda_cache(self) -> None:
        if self.device_str.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                with torch.cuda.device(self.device_str):
                    torch.cuda.empty_cache()

    def load(self) -> None:
        if self._model is not None:
            return
        t0 = time.time()
        sd = _load_vision_state_dict(self.model_dir, self.vision_model_dir)
        model = _build_torch_pixtral(self.cfg, self.device_str)
        model.load_state_dict(sd, strict=True)
        count = len(sd)
        del sd
        gc.collect()
        self._empty_cuda_cache()
        self._model = model
        log(f"loaded {count} Pixtral vision tensors onto {self.device_str} in {time.time() - t0:.1f}s")

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()
            self._empty_cuda_cache()
            log("idle: Pixtral vision weights unloaded")

    def encode(self, raw: bytes, max_rows: int) -> tuple[tuple[int, int, int, int], bytes]:
        import torch
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            resized_w, resized_h, n_vit_h, n_vit_w, n_llm_h, n_llm_w = compute_image_grid(w, h, self.cfg, max_rows)
            if (w, h) != (resized_w, resized_h):
                rgb = rgb.resize((resized_w, resized_h), Image.Resampling.BICUBIC)
            raw_rgb = rgb.tobytes()

        self.load()
        assert self._model is not None
        device = torch.device(self.device_str)
        with torch.inference_mode():
            arr = torch.frombuffer(bytearray(raw_rgb), dtype=torch.uint8).view(resized_h, resized_w, 3)
            px = arr.permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            px = ((px - mean) / std).to(torch.bfloat16)
            feats = self._model(px, n_vit_h, n_vit_w)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            blob = feats.view(torch.uint16).cpu().contiguous().numpy().tobytes()
            del arr, px, mean, std, feats
        return (n_vit_h, n_vit_w, n_llm_h, n_llm_w), blob


class EncoderService:
    """Single-worker-thread RPC service with bounded LRU cache and idle weight unload."""

    def __init__(
        self,
        cfg: PixtralConfig,
        backend: Any,
        *,
        max_images: int = 50,
        max_rows: int = 40000,
        max_bytes: int = 32 << 20,
        idle_unload_s: float = 0.0,
        cache_entries: int = DEFAULT_CACHE_ENTRIES,
        cache_mib: int = DEFAULT_CACHE_MIB,
    ) -> None:
        self.cfg = cfg
        self.backend = backend
        self.max_images = max_images
        self.max_rows = max_rows
        self.max_bytes = max_bytes
        self.idle_unload_s = idle_unload_s
        self.cache = LRUCache(cache_entries, cache_mib)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pixtral-vision")
        self.last_used = time.time()

    def _handle_on_worker(self, req: dict[str, Any]) -> tuple[list[dict[str, Any]], bytes]:
        recs = req.get("images") or []
        if not isinstance(recs, list) or not 1 <= len(recs) <= self.max_images:
            raise ValueError(f"between 1 and {self.max_images} images per request")
        limit = row_limit(req, self.max_rows)
        total = 0
        out: list[dict[str, Any]] = []
        blobs: list[bytes] = []
        encoded_any = False
        try:
            for idx, rec in enumerate(recs, 1):
                t0 = time.time()
                raw = decode_image_bytes(rec, self.max_bytes)
                remaining = limit - total
                if remaining < 1:
                    raise TooManyRows(f"at most {limit} visual rows per request; image {idx} exceeds budget")
                budget = min(self.cfg.max_rows_per_image, remaining)
                raw_digest = hashlib.sha256(raw).digest()
                cache_key = (raw_digest, budget)
                cached = self.cache.get(cache_key)
                if cached is not None:
                    rows, grid_list, img_hash, blob = cached
                    total += rows
                    if total > limit:
                        raise TooManyRows(f"at most {limit} visual rows per request; got {total}")
                    blobs.append(blob)
                    out.append(
                        {
                            "rows": rows,
                            "dim": self.cfg.text_hidden_size,
                            "hash": img_hash,
                            "grid": list(grid_list),
                            "ms": round(1e3 * (time.time() - t0), 1),
                            "bytes": len(raw),
                        }
                    )
                    continue

                encoded_any = True
                grid, blob = self.backend.encode(raw, budget)
                rows = grid[2] * grid[3]
                expected_bytes = rows * self.cfg.text_hidden_size * 2
                if len(blob) != expected_bytes:
                    raise RuntimeError(
                        f"encoder returned {len(blob)} bytes for {rows}x{self.cfg.text_hidden_size} BF16 "
                        f"(expected {expected_bytes})"
                    )
                total += rows
                if total > limit:
                    raise TooManyRows(f"at most {limit} visual rows per request; got {total}")
                img_hash = compute_image_hash(grid, rows, raw_digest, blob)
                grid_list = list(grid)
                self.cache.put(cache_key, rows, grid_list, img_hash, blob)
                blobs.append(blob)
                out.append(
                    {
                        "rows": rows,
                        "dim": self.cfg.text_hidden_size,
                        "hash": img_hash,
                        "grid": grid_list,
                        "ms": round(1e3 * (time.time() - t0), 1),
                        "bytes": len(raw),
                    }
                )
        finally:
            if encoded_any:
                gc.collect()
        self.last_used = time.time()
        return out, b"".join(blobs)

    def handle_request(self, req: dict[str, Any]) -> tuple[list[dict[str, Any]], bytes]:
        return self.worker.submit(self._handle_on_worker, req).result()

    def maybe_unload(self, now: float | None = None) -> bool:
        if self.idle_unload_s <= 0:
            return False
        t = time.time() if now is None else now
        if t - self.last_used <= self.idle_unload_s:
            return False

        def _do() -> bool:
            self.backend.unload()
            return True

        return self.worker.submit(_do).result()

    def preload(self) -> None:
        self.worker.submit(self.backend.load).result()

    def close(self) -> None:
        self.worker.shutdown(wait=True, cancel_futures=True)


class _TCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_tcp_server(host: str, port: int, svc: EncoderService) -> _TCPServer:
    """Create a TCP server speaking the little-endian binary framing vision protocol."""

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            sock = self.request
            sock.settimeout(60.0)
            while True:
                try:
                    (n,) = struct.unpack("<I", recv_exact(sock, 4))
                except (ConnectionError, OSError):
                    return
                if n == 0 or n > MAX_RPC_HEADER_BYTES:
                    return
                try:
                    req = json.loads(recv_exact(sock, n).decode("utf-8"))
                    if not isinstance(req, dict) or "images" not in req:
                        raise ValueError("request must be a JSON object with an 'images' list")
                    imgs, data = svc.handle_request(req)
                    hdr: dict[str, Any] = {"ok": True, "images": imgs}
                except Exception as exc:  # noqa: BLE001
                    log("error:", repr(exc))
                    hdr, data = {"ok": False, "error": str(exc)[:500]}, b""
                    if isinstance(exc, TooManyRows):
                        hdr["code"] = "too_many_rows"
                try:
                    sock.sendall(encode_reply_frame(hdr, data))
                except OSError:
                    return

    return _TCPServer((host, port), Handler)


def _env_nonneg_int(parser: argparse.ArgumentParser, name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        parser.error(f"invalid {name}: expected a non-negative integer")
    if val < 0:
        parser.error(f"invalid {name}: expected a non-negative integer")
    return val


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pixtral 30-layer vision encoder sidecar for Mistral 5 Nano")
    p.add_argument("--model", default="/model", help="Path to checkpoint dir with params.json and safetensors")
    p.add_argument(
        "--vision-model",
        default=None,
        help="Optional fallback dir containing vision.safetensors or base Pixtral shards (for text+MTP packs)",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=18950, help="TCP listen port (default: 18950)")
    p.add_argument("--device", default="cpu", help="Torch device (default: cpu; optional: cuda)")
    p.add_argument("--max-images", type=int, default=50, help="Max images per RPC request")
    p.add_argument("--max-rows", type=int, default=40000, help="Max total visual rows per RPC request")
    p.add_argument("--max-bytes", type=int, default=32 << 20, help="Max decoded bytes per image")
    p.add_argument(
        "--idle-unload-s",
        type=float,
        default=300.0,
        help="Unload weights after N idle seconds (0: keep loaded; default: 300)",
    )
    p.add_argument("--cache-entries", type=int, default=None, help="Max cached images in LRU (0: disable)")
    p.add_argument("--cache-mib", type=int, default=None, help="Max cached BF16 MiB in LRU (0: disable)")
    p.add_argument("--preload", action="store_true", help="Load weights before accepting connections")
    args = p.parse_args(argv)
    if args.cache_entries is None:
        args.cache_entries = _env_nonneg_int(p, "TF_VISION_CACHE_ENTRIES", DEFAULT_CACHE_ENTRIES)
    if args.cache_mib is None:
        args.cache_mib = _env_nonneg_int(p, "TF_VISION_CACHE_MIB", DEFAULT_CACHE_MIB)
    return args


def log(*parts: Any) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def main(
    argv: list[str] | None = None,
    backend_factory: Callable[[Path, PixtralConfig, str], Any] = TorchPixtralBackend,
) -> int:
    opts = parse_args(argv)
    model_dir = Path(opts.model)
    vision_dir = Path(opts.vision_model) if opts.vision_model else None
    cfg = load_pixtral_config(model_dir)
    if backend_factory is TorchPixtralBackend:
        backend = TorchPixtralBackend(model_dir, cfg, opts.device, vision_model_dir=vision_dir)
    else:
        backend = backend_factory(model_dir, cfg, opts.device)
    svc = EncoderService(
        cfg,
        backend,
        max_images=opts.max_images,
        max_rows=opts.max_rows,
        max_bytes=opts.max_bytes,
        idle_unload_s=opts.idle_unload_s,
        cache_entries=opts.cache_entries,
        cache_mib=opts.cache_mib,
    )
    if opts.preload or os.environ.get("VISION_PRELOAD", "0") == "1":
        svc.preload()

    stop_ev = threading.Event()

    def unloader() -> None:
        while not stop_ev.wait(30.0):
            try:
                svc.maybe_unload()
            except RuntimeError:
                break

    if opts.idle_unload_s > 0:
        threading.Thread(target=unloader, daemon=True).start()

    try:
        with make_tcp_server(opts.host, opts.port, svc) as srv:
            log(
                f"Pixtral sidecar listening on {opts.host}:{opts.port} "
                f"(device={opts.device}, layers={cfg.num_hidden_layers}, dim={cfg.text_hidden_size}, "
                f"cache={svc.cache.max_entries} entries/{svc.cache.max_bytes >> 20} MiB)"
            )
            srv.serve_forever()
    finally:
        stop_ev.set()
        svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
