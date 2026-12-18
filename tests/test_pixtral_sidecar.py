"""Pure-Python CPU unit tests for scripts/vision/pixtral_sidecar.py (Nano dim=3072, no torch or GPU required)."""

from __future__ import annotations

import base64
import json
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "vision"))
import pixtral_sidecar as sidecar  # noqa: E402


def _make_png(width: int, height: int, rgb: tuple[int, int, int] = (120, 80, 200)) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(row * height, 6))
        + chunk(b"IEND", b"")
    )


class _SyntheticBackend:
    """Deterministic pure-Python BF16 encoder backend matching NemoChonk-Nano shapes (dim=3072)."""

    def __init__(self, cfg: sidecar.PixtralConfig) -> None:
        self.cfg = cfg
        self.load_calls = 0
        self.unload_calls = 0
        self.encode_calls = 0
        self.loaded = False

    def load(self) -> None:
        self.load_calls += 1
        self.loaded = True

    def unload(self) -> None:
        if self.loaded:
            self.unload_calls += 1
            self.loaded = False

    def encode(self, raw: bytes, max_rows: int) -> tuple[tuple[int, int, int, int], bytes]:
        self.load()
        self.encode_calls += 1
        w, h = sidecar.probe_image_size(raw)
        _, _, vh, vw, lh, lw = sidecar.compute_image_grid(w, h, self.cfg, max_rows)
        rows = lh * lw
        pattern = struct.pack("<H", 0x3F80) * self.cfg.text_hidden_size
        return (vh, vw, lh, lw), pattern * rows


class PixtralSidecarTest(unittest.TestCase):
    def test_defaults_and_params_json_loading(self) -> None:
        cfg = sidecar.PixtralConfig()
        self.assertEqual(cfg.num_hidden_layers, 30)
        self.assertEqual(cfg.hidden_size, 2048)
        self.assertEqual(cfg.intermediate_size, 6144)
        self.assertEqual(cfg.num_attention_heads, 16)
        self.assertEqual(cfg.head_dim, 128)
        self.assertEqual(cfg.patch_size, 14)
        self.assertEqual(cfg.max_image_size, 1540)
        self.assertEqual(cfg.spatial_merge_size, 2)
        self.assertEqual(cfg.rope_theta, 10000.0)
        self.assertEqual(cfg.text_hidden_size, 3072)
        self.assertEqual(cfg.merger_in_dim, 8192)
        self.assertEqual((cfg.image_token_id, cfg.image_break_token_id, cfg.image_end_token_id), (10, 12, 13))

        with tempfile.TemporaryDirectory() as tmp:
            params = {
                "dim": 3072,
                "norm_eps": 1e-5,
                "vision_encoder": {
                    "num_hidden_layers": 30,
                    "hidden_size": 2048,
                    "intermediate_size": 6144,
                    "num_attention_heads": 16,
                    "patch_size": 14,
                    "max_image_size": 1540,
                    "spatial_merge_size": 2,
                    "rope_theta": 10000.0,
                    "add_pre_mm_projector_layer_norm": True,
                    "adapter_bias": False,
                    "projector_gelu_tanh_approximate": True,
                    "image_token_id": 10,
                    "image_break_token_id": 12,
                    "image_end_token_id": 13,
                },
            }
            (Path(tmp) / "params.json").write_text(json.dumps(params), encoding="utf-8")
            loaded = sidecar.load_pixtral_config(tmp)
            self.assertEqual(loaded, cfg)

    def test_expected_tensor_shapes_match_nano_checkpoint(self) -> None:
        shapes = sidecar.expected_tensor_shapes(sidecar.PixtralConfig())
        self.assertEqual(len(shapes), 276)
        self.assertEqual(shapes["vision_encoder.patch_conv.weight"], (2048, 3, 14, 14))
        self.assertEqual(shapes["vision_encoder.ln_pre.weight"], (2048,))
        self.assertEqual(shapes["vision_encoder.transformer.layers.0.feed_forward.w1.weight"], (6144, 2048))
        self.assertEqual(shapes["vision_encoder.transformer.layers.29.feed_forward.w2.weight"], (2048, 6144))
        self.assertEqual(shapes["vision_encoder.transformer.layers.29.feed_forward.w3.weight"], (6144, 2048))
        self.assertEqual(shapes["pre_mm_projector_norm.weight"], (2048,))
        self.assertEqual(shapes["patch_merger.merging_layer.weight"], (2048, 8192))
        self.assertEqual(shapes["vision_language_adapter.w_in.weight"], (3072, 2048))
        self.assertEqual(shapes["vision_language_adapter.w_out.weight"], (3072, 3072))

    def test_grid_geometry_and_token_layout(self) -> None:
        cfg = sidecar.PixtralConfig()
        self.assertEqual(sidecar.compute_image_grid(28, 28, cfg), (28, 28, 2, 2, 1, 1))
        self.assertEqual(sidecar.compute_image_grid(56, 84, cfg), (56, 84, 6, 4, 3, 2))
        rw, rh, vh, vw, lh, lw = sidecar.compute_image_grid(3080, 1540, cfg)
        self.assertLessEqual(max(rw, rh), 1540)
        self.assertEqual((rw % 28, rh % 28), (0, 0))
        self.assertEqual((vh, vw), (lh * 2, lw * 2))
        _, _, _, _, lh2, lw2 = sidecar.compute_image_grid(1540, 1540, cfg, max_rows=16)
        self.assertLessEqual(lh2 * lw2, 16)

        tokens = sidecar.build_token_layout(3, 2, cfg)
        self.assertEqual(tokens, [10, 10, 12, 10, 10, 12, 10, 10, 13])
        self.assertEqual(tokens.count(10), 6)
        self.assertEqual(tokens.count(12), 2)
        self.assertEqual(tokens.count(13), 1)

    def test_decode_image_bytes_and_cli_defaults(self) -> None:
        png = _make_png(28, 28)
        b64 = base64.b64encode(png).decode("ascii")
        self.assertEqual(sidecar.decode_image_bytes({"data": b64}, 1024), png)
        self.assertEqual(sidecar.decode_image_bytes({"source": {"data": b64}}, 1024), png)
        self.assertEqual(sidecar.decode_image_bytes({"url": f"data:image/png;base64,{b64}"}, 1024), png)
        self.assertEqual(sidecar.probe_image_size(png), (28, 28))

        with self.assertRaises(ValueError):
            sidecar.decode_image_bytes({"url": "https://example.com/a.png"}, 1024)
        with self.assertRaises(ValueError):
            sidecar.decode_image_bytes({"data": "!!!not-base64!!!"}, 1024)

        opts = sidecar.parse_args([])
        self.assertEqual(opts.device, "cpu")
        self.assertEqual(opts.host, "127.0.0.1")
        self.assertEqual(opts.port, 18950)
        self.assertIsNone(opts.vision_model)

        opts_vm = sidecar.parse_args(["--model", "/pack", "--vision-model", "/base-vision"])
        self.assertEqual(opts_vm.model, "/pack")
        self.assertEqual(opts_vm.vision_model, "/base-vision")

    def test_tcp_wire_protocol_lru_cache_and_idle_unload(self) -> None:
        cfg = sidecar.PixtralConfig()
        backend = _SyntheticBackend(cfg)
        svc = sidecar.EncoderService(cfg, backend, max_rows=100, idle_unload_s=0.05, cache_entries=8, cache_mib=64)
        png1 = _make_png(56, 28, (200, 10, 10))
        b64_1 = base64.b64encode(png1).decode("ascii")

        srv = sidecar.make_tcp_server("127.0.0.1", 0, svc)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                req = {"images": [{"data": b64_1}], "max_rows": 50}
                sock.sendall(sidecar.encode_request_frame(req))
                hdr1, blob1 = sidecar.read_reply_frame(sock)
                self.assertTrue(hdr1["ok"])
                self.assertEqual(len(hdr1["images"]), 1)
                img0 = hdr1["images"][0]
                self.assertEqual(img0["rows"], 2)
                self.assertEqual(img0["dim"], 3072)
                self.assertEqual(img0["grid"], [2, 4, 1, 2])
                self.assertEqual(len(blob1), 2 * 3072 * 2)
                self.assertEqual(backend.encode_calls, 1)

                sock.sendall(sidecar.encode_request_frame(req))
                hdr2, blob2 = sidecar.read_reply_frame(sock)
                self.assertTrue(hdr2["ok"])
                self.assertEqual(hdr2["images"][0]["hash"], img0["hash"])
                self.assertEqual(blob2, blob1)
                self.assertEqual(backend.encode_calls, 1)

                bad_req = {"images": [{"data": b64_1}, {"data": b64_1}], "max_rows": 1}
                sock.sendall(sidecar.encode_request_frame(bad_req))
                hdr3, blob3 = sidecar.read_reply_frame(sock)
                self.assertFalse(hdr3["ok"])
                self.assertEqual(hdr3.get("code"), "too_many_rows")
                self.assertEqual(blob3, b"")

            self.assertTrue(backend.loaded)
            self.assertTrue(svc.maybe_unload(now=time.time() + 10.0))
            self.assertFalse(backend.loaded)
            self.assertEqual(backend.unload_calls, 1)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5.0)
            svc.close()


if __name__ == "__main__":
    unittest.main()
