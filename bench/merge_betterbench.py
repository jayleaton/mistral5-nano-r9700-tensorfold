#!/usr/bin/env python3
"""Merge BetterBench 0.6.1 two-phase JSON outputs (--decode --prefill + --concurrency).

Preserves schema >= 2 fields, sets all three run flags in `config`, deduplicates
`sample_gate.under_sampled` entries, and records merge provenance in `env.notes`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def merge_betterbench(dec_pf: dict[str, Any], conc: dict[str, Any]) -> dict[str, Any]:
    """Merge a decode+prefill BetterBench JSON dict with a concurrency JSON dict."""
    if not isinstance(dec_pf, dict) or not isinstance(conc, dict):
        raise ValueError("both inputs must be BetterBench JSON objects")
    if "concurrency" not in conc or conc["concurrency"] is None:
        raise ValueError("concurrency phase JSON is missing 'concurrency' results")

    merged = dict(dec_pf)
    cfg = dict(dec_pf.get("config") or {})
    cfg["run_single_stream"] = True
    cfg["run_prefill"] = True
    cfg["run_concurrency"] = True
    merged["config"] = cfg
    merged["concurrency"] = conc["concurrency"]

    sg_a = (dec_pf.get("sample_gate") or {}).get("under_sampled") or []
    sg_b = (conc.get("sample_gate") or {}).get("under_sampled") or []
    seen: set[tuple[Any, str, Any]] = set()
    merged_sg: list[dict[str, Any]] = []
    for item in [*sg_a, *sg_b]:
        if not isinstance(item, dict):
            continue
        key = (item.get("section"), str(item.get("key")), item.get("metric"))
        if key not in seen:
            seen.add(key)
            merged_sg.append(item)
    merged_gate = dict(dec_pf.get("sample_gate") or {})
    merged_gate["under_sampled"] = merged_sg
    merged["sample_gate"] = merged_gate

    env = dict(dec_pf.get("env") or {})
    notes = dict(env.get("notes") or {})
    notes["merged_from"] = "betterbench-dec-pf.json+betterbench-conc.json"
    conc_ts = (conc.get("env") or {}).get("timestamp")
    if conc_ts:
        notes["concurrency_timestamp"] = conc_ts
    env["notes"] = notes
    merged["env"] = env
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge two-phase BetterBench 0.6.1 JSON files.")
    parser.add_argument("dec_pf", type=Path, help="Path to betterbench-dec-pf.json")
    parser.add_argument("conc", type=Path, help="Path to betterbench-conc.json")
    parser.add_argument("out", type=Path, help="Path to write merged betterbench.json")
    args = parser.parse_args(argv)

    a = json.loads(args.dec_pf.read_text(encoding="utf-8"))
    b = json.loads(args.conc.read_text(encoding="utf-8"))
    merged = merge_betterbench(a, b)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
