#!/usr/bin/env python3
"""Source-only sensitivity audit for the frozen HydroTPC scale boundary.

The script never opens an external-target file.  It combines the source-2015
validation rows already stored for the directional HydroTPC expert and the
large-cohort residual branch, then applies each pre-registered tau value to the
four source validation cohort sizes.  Tau=200 remains the paper value; this
audit is descriptive and must not select a new tau from target performance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


EXPECTED_SEEDS = [42, 142, 242, 342, 442, 542, 642, 742, 842, 942]
EXPECTED_TAUS = [100, 150, 200, 300, 500]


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
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def as_percent(value: float) -> float:
    value = float(value)
    return 100.0 * value if abs(value) <= 1.0000001 else value


def normalize_key(row: dict) -> tuple[str, float, int]:
    return row["basin"], round(float(row["removal"]), 8), int(row["mask_seed"])


def missing_rows(rows: list[dict]) -> dict[tuple[str, float, int], dict[str, float]]:
    result = {}
    for row in rows:
        mode = str(row.get("mode", "station"))
        if mode == "clean" or float(row.get("removal", 0.0)) <= 0:
            continue
        key = normalize_key(row)
        if key in result:
            raise ValueError(f"Duplicate source validation row: {key}")
        result[key] = {
            "macro_f1": as_percent(row["macro_f1"]),
            "ap": as_percent(row["ap"]),
        }
    return result


def candidate_counts(project: Path, basins: list[str]) -> dict[str, int]:
    counts = {}
    for basin in basins:
        path = project / "data" / f"{basin}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen source NPZ: {path}")
        with np.load(path, allow_pickle=False) as data:
            counts[basin] = int(np.sum(data["candidate_year"] == 2015))
    return counts


def load_directional_profile(protocol: dict, seed: int) -> tuple[dict, dict]:
    record = protocol["experts"][str(seed)]["v5"]
    candidates = [Path(record["meta"]), Path(record["path"]).with_name("COMPLETE.json")]
    for path in candidates:
        if path.is_file():
            wanted = record.get("meta_sha256")
            if wanted and sha256(path) != wanted:
                raise ValueError(f"Directional metadata hash mismatch: {path}")
            return read_json(path)["profile"], {
                "kind": "COMPLETE.json", "path": str(path), "sha256": sha256(path)
            }
    checkpoint = Path(record["path"])
    if checkpoint.is_file():
        if sha256(checkpoint) != record["sha256"]:
            raise ValueError(f"Directional checkpoint hash mismatch: {checkpoint}")
        import torch
        try:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            saved = torch.load(checkpoint, map_location="cpu")
        if "profile" not in saved:
            raise KeyError(f"Directional checkpoint lacks its source profile: {checkpoint}")
        return saved["profile"], {
            "kind": "selected.pt", "path": str(checkpoint), "sha256": sha256(checkpoint)
        }
    raise FileNotFoundError(
        "Directional source-selection evidence was not found. Checked:\n  "
        + "\n  ".join(map(str, candidates + [checkpoint]))
    )


def mean_by_basin(rows: dict, basins: list[str]) -> dict[str, dict[str, float]]:
    output = {}
    for basin in basins:
        selected = [value for key, value in rows.items() if key[0] == basin]
        if len(selected) != 4:
            raise ValueError(f"Expected four masked source-validation views for {basin}, got {len(selected)}")
        output[basin] = {
            metric: statistics.mean(row[metric] for row in selected)
            for metric in ("macro_f1", "ap")
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--representation-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--taus", type=int, nargs="+", default=EXPECTED_TAUS)
    args = parser.parse_args()

    project = args.project.resolve(strict=True)
    protocol_path = args.protocol.resolve(strict=True)
    representation_path = args.representation_report.resolve(strict=True)
    taus = list(args.taus)
    if taus != EXPECTED_TAUS:
        raise ValueError(f"The preregistered tau grid is {EXPECTED_TAUS}; received {taus}")

    protocol = read_json(protocol_path)
    representation = read_json(representation_path)
    seeds = list(protocol["seeds"])
    basins = list(protocol["source_basins"])
    if seeds != EXPECTED_SEEDS or representation.get("seeds") != EXPECTED_SEEDS:
        raise ValueError("Formal ten-seed protocol changed")
    if len(basins) != 4:
        raise ValueError("Source-only sensitivity requires exactly four source basins")

    counts = candidate_counts(project, basins)
    per_tau_seed = {tau: {} for tau in taus}
    per_tau_seed_basin = {tau: {} for tau in taus}
    directional_meta_hashes = {}

    for seed in seeds:
        directional_profile, directional_record = load_directional_profile(protocol, seed)
        directional_meta_hashes[str(seed)] = directional_record
        directional = missing_rows(directional_profile["rows"])
        large = missing_rows(representation["source_selection"][str(seed)]["on"]["rows"])
        if set(directional) != set(large):
            missing_directional = sorted(set(large) - set(directional))
            missing_large = sorted(set(directional) - set(large))
            raise ValueError(
                f"Source view keys differ at seed {seed}; "
                f"directional missing={missing_directional}, large missing={missing_large}"
            )

        directional_basin = mean_by_basin(directional, basins)
        large_basin = mean_by_basin(large, basins)
        for tau in taus:
            chosen = {
                basin: (directional_basin[basin] if counts[basin] < tau else large_basin[basin])
                for basin in basins
            }
            per_tau_seed_basin[tau][str(seed)] = chosen
            per_tau_seed[tau][str(seed)] = {
                metric: statistics.mean(chosen[basin][metric] for basin in basins)
                for metric in ("macro_f1", "ap")
            }

    summaries = {}
    reference = None
    for tau in taus:
        route = {
            basin: "directional_hydrological_encoding_branch"
            if counts[basin] < tau
            else "global_topology_interaction_branch"
            for basin in basins
        }
        metric_summary = {}
        for metric in ("macro_f1", "ap"):
            values = [per_tau_seed[tau][str(seed)][metric] for seed in seeds]
            basin_means = [
                statistics.mean(per_tau_seed_basin[tau][str(seed)][basin][metric] for seed in seeds)
                for basin in basins
            ]
            metric_summary[metric] = {
                "mean_percent": statistics.mean(values),
                "seed_sd_percent": statistics.stdev(values),
                "min_seed_percent": min(values),
                "max_seed_percent": max(values),
                "source_basin_cv": float(np.std(basin_means, ddof=0) / max(np.mean(basin_means), 1e-12)),
            }
        summaries[str(tau)] = {
            "route_by_source_basin": route,
            "directional_basin_count": sum(value.startswith("directional") for value in route.values()),
            "metrics": metric_summary,
            "per_seed_percent": per_tau_seed[tau],
            "per_seed_and_basin_percent": per_tau_seed_basin[tau],
        }
        if tau == 200:
            reference = metric_summary

    if reference is None:
        raise ValueError("Tau=200 is required as the frozen reference")
    for tau in taus:
        for metric in ("macro_f1", "ap"):
            summaries[str(tau)]["metrics"][metric]["delta_vs_tau200_pp"] = (
                summaries[str(tau)]["metrics"][metric]["mean_percent"]
                - reference[metric]["mean_percent"]
            )

    report = {
        "analysis": "HydroTPC source-only candidate-scale boundary sensitivity",
        "scope": "Four source basins, 2015 masked validation views; no external-target file opened",
        "interpretation": (
            "Descriptive sensitivity only. Tau=200 remains frozen; the grid must not be used "
            "to select a new boundary from external-target performance."
        ),
        "taus": taus,
        "formal_seeds": seeds,
        "source_candidate_counts_2015": counts,
        "inputs": {
            "protocol": {"path": str(protocol_path), "sha256": sha256(protocol_path)},
            "representation_report": {
                "path": str(representation_path),
                "sha256": sha256(representation_path),
            },
            "directional_source_metadata": directional_meta_hashes,
        },
        "external_target_opened": False,
        "tau_selected_by_this_audit": False,
        "results": summaries,
    }

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "SOURCE_ONLY_TAU_SENSITIVITY_REPORT.json", report)

    with (out / "SOURCE_ONLY_TAU_SENSITIVITY_TABLE.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "tau", "directional_source_basins", "global_source_basins",
            "macro_f1_mean_percent", "macro_f1_seed_sd_percent", "macro_f1_delta_vs_tau200_pp",
            "ap_mean_percent", "ap_seed_sd_percent", "ap_delta_vs_tau200_pp",
        ])
        for tau in taus:
            item = summaries[str(tau)]
            directional = [b for b, r in item["route_by_source_basin"].items() if r.startswith("directional")]
            global_ = [b for b, r in item["route_by_source_basin"].items() if r.startswith("global")]
            writer.writerow([
                tau, ";".join(directional), ";".join(global_),
                item["metrics"]["macro_f1"]["mean_percent"],
                item["metrics"]["macro_f1"]["seed_sd_percent"],
                item["metrics"]["macro_f1"]["delta_vs_tau200_pp"],
                item["metrics"]["ap"]["mean_percent"],
                item["metrics"]["ap"]["seed_sd_percent"],
                item["metrics"]["ap"]["delta_vs_tau200_pp"],
            ])

    lines = [
        "# HydroTPC source-only tau sensitivity",
        "",
        "This audit uses only source-2015 masked validation results. It does not open an external target.",
        "Tau=200 remains the frozen paper setting; the grid is descriptive rather than a new selection stage.",
        "",
        "| tau | directional basins | Macro-F1 mean+-SD (%) | delta vs 200 | AP mean+-SD (%) | delta vs 200 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for tau in taus:
        item = summaries[str(tau)]
        f1 = item["metrics"]["macro_f1"]
        ap = item["metrics"]["ap"]
        lines.append(
            f"| {tau} | {item['directional_basin_count']}/4 | "
            f"{f1['mean_percent']:.3f}+-{f1['seed_sd_percent']:.3f} | {f1['delta_vs_tau200_pp']:+.3f} | "
            f"{ap['mean_percent']:.3f}+-{ap['seed_sd_percent']:.3f} | {ap['delta_vs_tau200_pp']:+.3f} |"
        )
    (out / "SOURCE_ONLY_TAU_SENSITIVITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("SOURCE_ONLY_TAU_SENSITIVITY_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
