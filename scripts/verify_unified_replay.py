#!/usr/bin/env python3
"""Require a prediction-only replay to reproduce the archived formal point estimates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--target-key", required=True)
    parser.add_argument("--atol", type=float, default=0.00005)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_path = args.run / "SCALE_AWARE_ROUTING_REPORT.json"
    reference_path = args.reference_run / "SCALE_AWARE_ROUTING_REPORT.json"
    current = read(run_path)["results"][args.target_key]
    reference = read(reference_path)["results"][args.target_key]
    if current["selected_path"] != reference["selected_path"]:
        raise ValueError("Prediction-only replay selected a different scale route")
    differences = {}
    for arm in ("global_topology_anchor", "HydroTPC_scale_aware"):
        differences[arm] = {}
        for metric in ("macro_f1", "ap"):
            actual = current["missing_summary_percent"][arm][metric]
            expected = reference["missing_summary_percent"][arm][metric]
            delta = float(actual - expected)
            differences[arm][metric] = {"replay": actual, "reference": expected,
                                        "difference": delta}
            if abs(delta) >= args.atol:
                raise ValueError(f"Replay differs: {arm}/{metric}: {actual} vs {expected}")
    result = {
        "status": "PASS", "target": args.target_key,
        "scope": "Frozen-checkpoint and frozen-adapter prediction-only replay; no training",
        "tolerance": args.atol, "differences": differences,
        "replay_report_sha256": sha(run_path),
        "reference_report_sha256": sha(reference_path),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output.exists():
        if args.output.read_text(encoding="utf-8") != content:
            raise ValueError("Existing replay verification differs")
    else:
        args.output.write_text(content, encoding="utf-8")
    print("UNIFIED_PREDICTION_REPLAY_PASS", args.output)


if __name__ == "__main__":
    main()
