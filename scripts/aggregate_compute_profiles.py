#!/usr/bin/env python3
"""Aggregate locked-inference profile JSON files across seeds."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def mean_sd(values):
    values = [float(value) for value in values]
    return {"mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="append", type=Path, required=True,
                        help="Repeat for each profile JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = []
    for path in args.profile:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") != "PASS" or data.get("target_supervision_read") is not False:
            raise ValueError(f"Profile did not pass leakage checks: {path}")
        rows.append(data)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["lineage"]["model"]].append(row)
    result = {"status": "PASS", "profile_count": len(rows), "models": {}}
    csv_rows = []
    for model, items in sorted(grouped.items()):
        seeds = sorted(int(item["lineage"]["seed"]) for item in items)
        parameters = {item["model"]["parameters_total"] for item in items}
        targets = {item["lineage"]["target"] for item in items}
        workloads = {(item["workload"]["candidate_count"], item["workload"]["removal"],
                      item["workload"]["mask_seed"]) for item in items}
        devices = {item["environment"]["device_name"] for item in items}
        if len(parameters) != 1 or len(targets) != 1 or len(workloads) != 1 or len(devices) != 1:
            raise ValueError(f"Incomparable profiles for model {model}")
        summary = {
            "seeds": seeds, "target": next(iter(targets)), "workload": list(next(iter(workloads))),
            "device_name": next(iter(devices)), "parameters_total": next(iter(parameters)),
            "training_seconds": mean_sd(item["model"]["training_seconds_recorded"] for item in items),
            "prepare_plus_forward_mean_ms": mean_sd(
                item["latency"]["prepare_plus_forward"]["mean_ms"] for item in items),
            "forward_only_mean_ms": mean_sd(
                item["latency"]["forward_only"]["mean_ms"] for item in items),
            "cuda_peak_allocated_bytes": mean_sd(
                item["memory"]["cuda_peak_allocated_bytes"] for item in items),
        }
        result["models"][model] = summary
        csv_rows.append({
            "model": model, "seed_count": len(seeds), "parameters_total": summary["parameters_total"],
            "training_seconds_mean": summary["training_seconds"]["mean"],
            "training_seconds_sd": summary["training_seconds"]["sd"],
            "prepare_plus_forward_ms_mean": summary["prepare_plus_forward_mean_ms"]["mean"],
            "prepare_plus_forward_ms_sd": summary["prepare_plus_forward_mean_ms"]["sd"],
            "forward_only_ms_mean": summary["forward_only_mean_ms"]["mean"],
            "forward_only_ms_sd": summary["forward_only_mean_ms"]["sd"],
            "cuda_peak_allocated_bytes_max": summary["cuda_peak_allocated_bytes"]["max"],
            "device_name": summary["device_name"], "target": summary["target"],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    print("COMPUTE_PROFILE_AGGREGATE_COMPLETE", args.output)


if __name__ == "__main__":
    main()
