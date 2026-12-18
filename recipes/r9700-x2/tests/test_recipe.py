"""Recipe self-tests for recipes/r9700-x2.

Run with:
  PYTHONPATH=KIT/kit:KIT/testkit/src python3 -m unittest discover -s recipes/r9700-x2/tests
"""

from __future__ import annotations

import datetime
import json
import unittest
from pathlib import Path

from recipe_kit import check, hardware, manifest, profiles
from tensorfold_testkit.gates import hashes

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]


class RecipeR9700x2Tests(unittest.TestCase):
    def test_gate_files_load_and_include_image_prompt(self) -> None:
        table = hashes.load(ROOT / "gates" / "hashes.json")
        self.assertIn("*", table["expected"])
        self.assertTrue(any(p.get("kind") == "image" for p in table["prompts"].values()))
        conf = json.loads((ROOT / "gates" / "conformance.json").read_text(encoding="utf-8"))
        self.assertIsInstance(conf["prompts"], dict)
        self.assertEqual(conf["sampled"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})

    def test_manifest_and_kit_check_clean(self) -> None:
        recipe = manifest.load(ROOT)
        plan = profiles.load(recipe)
        hw = hardware.load(recipe.hardware, directory=REPO_ROOT / "hardware")
        table = hashes.load(ROOT / "gates" / "hashes.json")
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
            readme_path=ROOT / "README.md",
        )
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
