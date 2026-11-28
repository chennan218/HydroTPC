#!/usr/bin/env python3
"""Audit already locked ten-seed GraphGPS external-target evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


EXPECTED_SEEDS = [42, 142, 242, 342, 442, 542, 642, 742, 842, 942]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit_one(protocol_path: Path, report_path: Path) -> dict:
    protocol = read_json(protocol_path)
    report = read_json(report_path)
    if protocol.get("seeds") != EXPECTED_SEEDS or report.get("seeds") != EXPECTED_SEEDS:
        raise ValueError(f"Ten-seed protocol changed in {report_path}")
    if len(protocol.get("targets", {})) != 1 or len(report.get("results", {})) != 1:
        raise ValueError(f"Expected one target in {report_path}")
    alias, target_record = next(iter(protocol["targets"].items()))
    result_alias, result = next(iter(report["results"].items()))
    if alias != result_alias or target_record["target"] != result["target"]:
        raise ValueError(f"Protocol/report target mismatch in {report_path}")

    per_seed = result["missing_per_seed_percent"]
    if [int(seed) for seed in per_seed] != EXPECTED_SEEDS:
        raise ValueError(f"Missing or reordered seeds in {report_path}")
    values = {
        metric: [float(per_seed[str(seed)]["GraphGPS_anchor"][metric]) for seed in EXPECTED_SEEDS]
        for metric in ("macro_f1", "ap")
    }
    recalculated = {
        metric: {
            "mean_percent": statistics.mean(numbers),
            "seed_sd_percent": statistics.stdev(numbers),
            "by_seed_percent": dict(zip(map(str, EXPECTED_SEEDS), numbers)),
        }
        for metric, numbers in values.items()
    }
    stored = result["missing_summary_percent"]["GraphGPS_anchor"]
    for metric in ("macro_f1", "ap"):
        if abs(recalculated[metric]["mean_percent"] - float(stored[metric])) > 1e-8:
            raise ValueError(f"GraphGPS {metric} summary does not reproduce in {report_path}")
    return {
        "target_alias": alias,
        "target": target_record["target"],
        "target_sha256": target_record["sha256"],
        "candidate_count": int(result["candidates"]),
        "prediction_lock_sha256": report["prediction_lock_sha256"],
        "protocol": {"path": str(protocol_path), "sha256": sha256(protocol_path)},
        "representation_report": {"path": str(report_path), "sha256": sha256(report_path)},
        "graphgps_anchor": recalculated,
        "stored_summary_reproduced": True,
        "rerun_required": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", metavar=("PROTOCOL", "REPORT"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    items = [audit_one(Path(protocol).resolve(strict=True), Path(report).resolve(strict=True)) for protocol, report in args.pair]
    if len({item["target"] for item in items}) != len(items):
        raise ValueError("Duplicate GraphGPS target supplied")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "analysis": "Existing locked GraphGPS external-target evidence audit",
        "formal_seeds": EXPECTED_SEEDS,
        "method": "Recalculate ten-seed mean and sample SD from locked per-seed missing-layout results",
        "target_labels_reopened": False,
        "model_rerun": False,
        "results": items,
    }
    write_json(out / "GRAPHGPS_EXISTING_EXTERNAL_AUDIT.json", payload)
    with (out / "GRAPHGPS_EXISTING_EXTERNAL_AUDIT.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target", "candidate_count", "macro_f1_mean_percent", "macro_f1_seed_sd_percent", "ap_mean_percent", "ap_seed_sd_percent"])
        for item in items:
            writer.writerow([
                item["target"], item["candidate_count"],
                item["graphgps_anchor"]["macro_f1"]["mean_percent"],
                item["graphgps_anchor"]["macro_f1"]["seed_sd_percent"],
                item["graphgps_anchor"]["ap"]["mean_percent"],
                item["graphgps_anchor"]["ap"]["seed_sd_percent"],
            ])
    lines = [
        "# Existing locked GraphGPS external-target audit", "",
        "No model or target data was reopened. Means and sample SDs are reproduced from locked per-seed results.", "",
        "| Target | Candidates | Macro-F1 mean+-SD (%) | AP mean+-SD (%) |",
        "|---|---:|---:|---:|",
    ]
    for item in items:
        f1 = item["graphgps_anchor"]["macro_f1"]
        ap = item["graphgps_anchor"]["ap"]
        lines.append(f"| {item['target']} | {item['candidate_count']} | {f1['mean_percent']:.3f}+-{f1['seed_sd_percent']:.3f} | {ap['mean_percent']:.3f}+-{ap['seed_sd_percent']:.3f} |")
    (out / "GRAPHGPS_EXISTING_EXTERNAL_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("GRAPHGPS_EXISTING_EXTERNAL_AUDIT_COMPLETE", len(items), "targets", flush=True)


if __name__ == "__main__":
    main()
