"""Validation tests for hardware/r9700x2.toml, schema-2 recipe, gates, README C13, roofline scaling, and BetterBench mock receipts."""

from __future__ import annotations

import datetime
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from recipe_kit import check, cli, engine, hardware, manifest, profiles, results, roofline
from tensorfold_testkit import receipt
from tensorfold_testkit.gates import hashes

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_REV = "e5a9f1447139b2e7c7671aaa6dc2e7d7b205ec7c"
ENGINE_REV = "afc940ec789cfa6236a10f82cd3294696c1c44dd"
ENGINE_TREE = "20acfce84f4762751f14181f96d14ce3754222e3"
WEIGHTS_REV = "791d8242d4a87ee782be21033d3b712e08f8886c"
EXPECTED_POLICY = "exl3_int8=on,kv=nvme,kv_host_mib=1536,kv_hot_blocks=2048,graphs=on,shm_ar=on"


class HardwareAndRecipeTest(unittest.TestCase):
    def test_r9700x2_hardware_profile_and_verified_roofline_receipt(self) -> None:
        hw = hardware.load("r9700x2", directory=REPO_ROOT / "hardware")
        self.assertEqual(hw.arch, "gfx1201")
        self.assertEqual(hw.gpu, "gfx1201")
        self.assertEqual(hw.ranks, 2)
        self.assertEqual(hw.max_ranks, 4)
        self.assertEqual(hw.sku, "AMD Radeon AI PRO R9700")
        self.assertAlmostEqual(hw.memory_gib or 0.0, 31.86, places=2)
        self.assertFalse(hw.unified)
        self.assertEqual(hw.transport, "pcie-p2p")
        self.assertEqual(hw.multi_card_env, {"ROCR_VISIBLE_DEVICES": "0,1"})
        self.assertEqual(hw.power.get("limit_w"), 300)
        self.assertTrue(hw.nvme)
        self.assertEqual(hw.nvme.get("ram_cache_gib"), 16)
        self.assertEqual(hw.roofline.get("source"), "measured")
        self.assertAlmostEqual(float(hw.roofline["dram_gbps"]), 631.9, places=1)
        self.assertAlmostEqual(float(hw.roofline["fp8_tflops"]), 380.0, places=1)
        self.assertAlmostEqual(float(hw.roofline["bf16_tflops"]), 165.0, places=1)
        self.assertEqual(hw.thermal["resume_c"], 88)
        self.assertEqual(hw.thermal["pause_c"], 95)
        self.assertEqual(hw.thermal["hard_c"], 105)

        rec_path = REPO_ROOT / str(hw.roofline["receipt"])
        rec = receipt.verify(rec_path)
        self.assertEqual(rec["kind"], "roofline")
        self.assertFalse(rec["mock"])
        self.assertAlmostEqual(rec["ceilings"]["dram_gbps"], 631.9, places=1)

    def test_r9700_x2_recipe_passes_all_kit_checks(self) -> None:
        recipe_dir = REPO_ROOT / "recipes" / "r9700-x2"
        recipe = manifest.load(recipe_dir)
        plan = profiles.load(recipe)
        hw = hardware.load(recipe.hardware, directory=REPO_ROOT / "hardware")
        table = hashes.load(recipe_dir / "gates" / "hashes.json")

        self.assertEqual(recipe.schema, 2)
        self.assertEqual(recipe.kit_rev, KIT_REV)
        self.assertEqual(recipe.model, "kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8")
        self.assertEqual(recipe.model_type, "mistral5")
        self.assertEqual(recipe.format, "exl3-int8")
        self.assertEqual(recipe.ships, ("default",))
        self.assertEqual(recipe.engines["hip"].rev, ENGINE_REV)
        self.assertEqual(recipe.engines["hip"].tree, ENGINE_TREE)
        self.assertEqual(len(engine.patches(recipe.root, recipe.engines["hip"].series)), 10)
        self.assertEqual(recipe.data["weights"]["rev"], WEIGHTS_REV)
        self.assertEqual(recipe.data["weights"]["sha256"], "config/kusuriya-3.25bpw.sha256")
        self.assertEqual(recipe.model_exacts.modalities, ("text", "image"))
        self.assertEqual(recipe.model_exacts.max_context, 512000)

        bb = recipe.data["betterbench"]
        self.assertEqual(bb["max_model_len"], 512000)
        self.assertEqual(bb["passes"], 20)
        self.assertEqual(bb["concurrency"], [1, 2, 4, 8, 16])
        self.assertEqual(bb["prefill_depths"], [2000, 8000, 16000, 32000, 64000, 128000, 250000])

        findings = check.check(
            plan,
            set(hw.all_env),
            datetime.date.today(),
            topology=recipe.topology,
            hardware_profiles={hw.name},
            model_exacts=recipe.model_exacts,
            ships=recipe.ships,
            schema=recipe.schema,
            model_type=recipe.model_type,
            hashes_prompts=table["prompts"],
            nvme_hardware={hw.name} if hw.nvme else set(),
            readme_path=recipe_dir / "README.md",
        )
        self.assertEqual(findings, [], f"Kit findings in {recipe_dir.name}: {findings}")

        rendered = profiles.render_for(recipe, plan, "default", hw)
        self.assertEqual(rendered.tp, 2)
        self.assertEqual(rendered.pp, 1)
        self.assertIn("--context", rendered.args)
        ctx_idx = rendered.args.index("--context")
        self.assertEqual(rendered.args[ctx_idx + 1], "512000")
        self.assertIn("--vision", rendered.args)
        self.assertIn("--vision-endpoint", rendered.args)
        self.assertIn("--prompt-cache-disk", rendered.args)
        self.assertIn("--prompt-cache-gib", rendered.args)
        self.assertIn("--mtp-depth", rendered.args)
        self.assertIn("--mtp-shortlist", rendered.args)
        self.assertEqual(rendered.env.get("ROCR_VISIBLE_DEVICES"), "0,1")
        self.assertEqual(rendered.env.get("TF_POLICY"), EXPECTED_POLICY)

        # Verify kit roofline scaling across TP=2 ranks
        ev = roofline.evaluate_target(
            {"cold.8192": 14000.0, "decode.code.x1": 200.0},
            hw.roofline,
            recipe.model_exacts,
            ranks=2,
        )
        self.assertIn("prefill_cells", ev)
        self.assertIn("decode_x1_cells", ev)
        self.assertAlmostEqual(ev["decode_x1_cells"]["decode.code.x1"], 69.0, delta=0.5)

    def test_readmes_pass_c13_roofline_check(self) -> None:
        for path in (
            REPO_ROOT / "README.md",
            REPO_ROOT / "recipes" / "r9700-x2" / "README.md",
        ):
            self.assertIsNone(results.check_readme_roofline(path), f"C13 failed on {path}")

    def test_gates_prompts_and_requests(self) -> None:
        gdir = REPO_ROOT / "recipes" / "r9700-x2" / "gates"
        table = hashes.load(gdir / "hashes.json")
        self.assertEqual(table["sampled"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertIn("vision-swatch", table["prompts"])
        path, body = hashes.request(table, "vision-swatch", 1234, sampled=False)
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["temperature"], 0)
        self.assertTrue(body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))
        _, sampled_body = hashes.request(table, "fibonacci-raw", 1234, sampled=True)
        self.assertEqual(sampled_body["temperature"], 1.0)
        self.assertEqual(sampled_body["min_p"], 0.005)
        conf = json.loads((gdir / "conformance.json").read_text(encoding="utf-8"))
        self.assertEqual(conf["sampled"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})

    def test_recipe_betterbench_mock_r9700x2(self) -> None:
        orig_load = hardware.load

        def _load_local(name: str, directory: Path = hardware.HARDWARE_DIR) -> hardware.Hardware:
            if (REPO_ROOT / "hardware" / f"{name}.toml").is_file():
                return orig_load(name, directory=REPO_ROOT / "hardware")
            return orig_load(name, directory=directory)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bb-r9700x2"
            with mock.patch.object(hardware, "load", side_effect=_load_local):
                rc = cli.main(
                    [
                        "betterbench",
                        "--recipe",
                        str(REPO_ROOT / "recipes" / "r9700-x2"),
                        "--kit-dev",
                        "--mock",
                        "--out",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            rec = receipt.verify(out_dir / "receipt.json")
            self.assertEqual(rec["kind"], "betterbench")
            self.assertTrue(rec["mock"])
            self.assertEqual(rec["config"]["max_model_len"], 512000)


if __name__ == "__main__":
    unittest.main()
