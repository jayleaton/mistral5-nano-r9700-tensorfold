"""Tests for BetterBench 0.6.1 config/merge, weights checksums, and public hygiene/secret helpers."""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tensorfold_testkit import betterbench as tk_bb
from tensorfold_testkit import coding_acceptance as tk_ca

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bench"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_secrets  # noqa: E402
import merge_betterbench  # noqa: E402
import safe_exec  # noqa: E402

SHA256_LINE = re.compile(r"^[0-9a-f]{64}  \S+$")


class BetterBenchAndHygieneTest(unittest.TestCase):
    def test_bb_config_matches_canonical_betterbench_061_suite(self) -> None:
        cfg = json.loads((REPO_ROOT / "bench" / "bb-config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["runs_per_category"], 20)
        self.assertEqual(cfg["warmup"], 3)
        self.assertTrue(cfg["unique_nonce"])
        self.assertEqual(cfg["concurrency_levels"], [1, 2, 4, 8, 16])
        self.assertEqual(cfg["concurrency_requests"], 48)
        self.assertEqual(cfg["prefill_depths"], [2000, 8000, 16000, 32000, 64000, 128000, 250000])
        self.assertEqual(cfg["prefill_runs"], 8)
        self.assertEqual(cfg["prefill_warmup"], 2)
        self.assertAlmostEqual(sum(cfg["weights"].values()), 1.0, places=6)
        self.assertEqual(cfg["conf"], 0.95)
        self.assertEqual(cfg["target_mde_pct"], 1.0)

    def test_merge_betterbench_dedups_and_loads_in_testkit(self) -> None:
        mock_full = tk_bb.mock_results("mistral5-nano")
        dec_pf = {
            "schema": mock_full["schema"],
            "config": {"run_single_stream": True, "run_prefill": True, "run_concurrency": False},
            "single_stream": mock_full["single_stream"],
            "prefill": mock_full["prefill"],
            "sample_gate": {
                "under_sampled": [
                    {"section": "prefill", "key": 131072, "metric": "pp_tps"},
                    {"section": "single_stream", "key": "code", "metric": "decode_tps"},
                ]
            },
            "env": {"timestamp": "2026-12-18T14:00:00Z", "notes": {"hardware": "r9700-x2"}},
        }
        conc = {
            "schema": mock_full["schema"],
            "config": {"run_single_stream": False, "run_prefill": False, "run_concurrency": True},
            "concurrency": mock_full["concurrency"],
            "sample_gate": {
                "under_sampled": [
                    {"section": "prefill", "key": 131072, "metric": "pp_tps"},
                    {"section": "concurrency", "key": 16, "metric": "aggregate_tps"},
                ]
            },
            "env": {"timestamp": "2026-12-18T14:15:00Z"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            p_a = Path(tmp) / "dec-pf.json"
            p_b = Path(tmp) / "conc.json"
            p_out = Path(tmp) / "betterbench.json"
            p_a.write_text(json.dumps(dec_pf), encoding="utf-8")
            p_b.write_text(json.dumps(conc), encoding="utf-8")
            rc = merge_betterbench.main([str(p_a), str(p_b), str(p_out)])
            self.assertEqual(rc, 0)

            loaded = tk_bb.load(p_out)
            self.assertTrue(loaded["config"]["run_single_stream"])
            self.assertTrue(loaded["config"]["run_prefill"])
            self.assertTrue(loaded["config"]["run_concurrency"])
            self.assertEqual(len(loaded["sample_gate"]["under_sampled"]), 3)
            self.assertEqual(loaded["env"]["notes"]["concurrency_timestamp"], "2026-12-18T14:15:00Z")
            summary = tk_bb.summarize(loaded)
            self.assertIsNotNone(summary["single_stream"]["decode_tps"])
            self.assertTrue(summary["concurrency"])
            self.assertTrue(summary["prefill"])

    def test_safe_exec_strips_credentials(self) -> None:
        fake_env = {
            "PATH": "/usr/bin:/bin",
            "OPENAI_API_KEY": "sk-" + "proj-" + "0" * 24,
            "HF_TOKEN": "hf_" + "A" * 34,
            "BENIGN_VAR": "ok-value",
            "SNEAKY_VAR": "ghp_" + "B" * 34,
            "BASH_ENV": "/tmp/hook.sh",
            "SSH_AUTH_SOCK": "/tmp/agent.sock",
        }
        cleaned = safe_exec.child_environment(fake_env)
        self.assertIn("PATH", cleaned)
        self.assertIn("BENIGN_VAR", cleaned)
        self.assertIn("SSH_AUTH_SOCK", cleaned)
        self.assertNotIn("OPENAI_API_KEY", cleaned)
        self.assertNotIn("HF_TOKEN", cleaned)
        self.assertNotIn("SNEAKY_VAR", cleaned)
        self.assertNotIn("BASH_ENV", cleaned)

    def test_check_secrets_masks_findings_and_allows_placeholders(self) -> None:
        sample = "\n".join(
            [
                "api_" + 'key = "<placeholder>"',
                'token = "hf_' + "Z" * 32 + '"',
            ]
        )
        found = list(check_secrets.findings(sample, "synthetic.py", []))
        self.assertTrue(found)
        for _, _, masked in found:
            self.assertNotIn("ZZZZZZZZ", masked)

    def test_checksum_manifests_are_well_formed(self) -> None:
        for rel in ("config/kusuriya-3.25bpw.sha256", "config/weights.sha256", "config/pack.sha256"):
            lines = [
                line.strip()
                for line in (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            self.assertTrue(lines, f"{rel} has no checksum entries")
            for line in lines:
                self.assertRegex(line, SHA256_LINE)
        kusuriya_lines = [
            line.strip()
            for line in (REPO_ROOT / "config" / "kusuriya-3.25bpw.sha256").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertEqual(len(kusuriya_lines), 11)

    def test_committed_302b4ca0_betterbench_receipts_verify(self) -> None:
        rdir = REPO_ROOT / "results"
        dec_raw = tk_bb.load(rdir / "bb_302b4ca0_decode.json")
        dec = tk_bb.summarize(dec_raw)
        self.assertEqual(dec["betterbench_version"], "0.6.1")
        self.assertEqual(dec["single_stream"]["ok"], 160)
        self.assertEqual(dec["single_stream"]["total"], 160)
        weights = dec_raw["config"]["weights"]
        cat_meds = {
            k: statistics.median([r["decode_tps"] for r in runs if r.get("ok")])
            for k, runs in dec_raw["single_stream"].items()
        }
        weighted = sum(weights[k] * cat_meds[k] for k in weights)
        self.assertAlmostEqual(weighted, 152.33, places=1)
        self.assertAlmostEqual(dec["single_stream"]["by_category"]["code"], 155.13, places=1)
        self.assertAlmostEqual(dec["single_stream"]["by_category"]["chat"], 139.6, places=1)
        self.assertAlmostEqual(dec["single_stream"]["by_category"]["json"], 174.88, places=1)
        self.assertAlmostEqual(dec["single_stream"]["by_category"]["math"], 169.52, places=1)

        pf = tk_bb.summarize(tk_bb.load(rdir / "bb_302b4ca0_prefill.json"))
        by_depth = {row["target_depth"]: row["pp_tps_med"] for row in pf["prefill"]}
        self.assertAlmostEqual(by_depth[8000], 6227.4, places=1)
        self.assertAlmostEqual(by_depth[64000], 6031.8, places=1)
        self.assertAlmostEqual(by_depth[128000], 5951.03, places=1)

        conc = tk_bb.summarize(tk_bb.load(rdir / "bb_302b4ca0_conc.json"))
        self.assertEqual(sum(row["ok"] for row in conc["concurrency"]), 240)
        by_lvl = {row["level"]: row["aggregate_tps"] for row in conc["concurrency"]}
        self.assertAlmostEqual(by_lvl[1], 145.95, places=1)
        self.assertAlmostEqual(by_lvl[16], 406.35, places=1)

    def test_committed_03e39d5c_receipts_verify(self) -> None:
        rdir = REPO_ROOT / "results"
        bb_raw = tk_bb.load(rdir / "bb_03e39d5c.json")
        bb = tk_bb.summarize(bb_raw)
        self.assertEqual(bb["betterbench_version"], "0.6.1")
        self.assertEqual(bb["single_stream"]["ok"], 40)
        self.assertEqual(bb["single_stream"]["total"], 40)
        weights = bb_raw["config"]["weights"]
        cat_meds = {
            k: statistics.median([r["decode_tps"] for r in runs if r.get("ok")])
            for k, runs in bb_raw["single_stream"].items()
        }
        weighted = sum(weights[k] * cat_meds[k] for k in weights)
        self.assertAlmostEqual(weighted, 234.49, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["code"], 240.34, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["chat"], 215.33, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["json"], 252.21, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["math"], 252.38, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["file_edit"], 257.86, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["prose"], 188.57, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["reasoning"], 222.96, places=1)
        self.assertAlmostEqual(bb["single_stream"]["by_category"]["summarization"], 258.97, places=1)

        by_depth = {row["target_depth"]: row["pp_tps_med"] for row in bb["prefill"]}
        self.assertEqual(len(by_depth), 7)
        self.assertAlmostEqual(by_depth[64000], 11852.0, places=0)
        self.assertAlmostEqual(by_depth[128000], 3127.2, places=1)
        self.assertAlmostEqual(by_depth[250000], 1500.7, places=1)

        self.assertEqual(sum(row["ok"] for row in bb["concurrency"]), 80)
        by_lvl = {row["level"]: row["aggregate_tps"] for row in bb["concurrency"]}
        self.assertAlmostEqual(by_lvl[1], 231.0, places=0)
        self.assertAlmostEqual(by_lvl[8], 584.3, places=0)
        self.assertAlmostEqual(by_lvl[16], 654.5, places=0)

        ca = tk_ca.load(rdir / "coding-acceptance.json")
        self.assertEqual(ca["verdict"], "PASS")
        self.assertFalse(ca["mock"])
        for gate_name in ("tool_calling", "multi_chat", "nvme_kv", "observability"):
            self.assertTrue(ca["gates"][gate_name]["passed"], gate_name)
        self.assertAlmostEqual(ca["gates"]["multi_chat"]["interleaved"]["decode_tps"], 75.68, places=2)

    def test_run_coding_acceptance_script_passes_in_mock_mode(self) -> None:
        script = REPO_ROOT / "bench" / "run_coding_acceptance.sh"
        self.assertTrue(script.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "MOCK": "1",
                "OUT_DIR": tmp,
                "PROMPT_TOKENS": "128",
                "SPILL_TOKENS": "128",
                "MIN_DECODE_TPS": "1.0",
                "MIN_TIERED_DECODE_TPS": "1.0",
                "MIN_TIERED_PREFILL_TPS": "1.0",
            }
            proc = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            doc = tk_ca.load(Path(tmp) / "coding-acceptance.json")
            self.assertEqual(doc["verdict"], "PASS")
            self.assertEqual(doc["model"], "mistral5-nano")


if __name__ == "__main__":
    unittest.main()
