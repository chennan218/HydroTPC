"""Consolidate locked HydroTPC scale-aware reports into a paper-ready evidence file."""

import argparse
import hashlib
import json
from pathlib import Path


EXPECTED_SEEDS = [42, 142, 242, 342, 442, 542, 642, 742, 842, 942]
PATH_NAMES = {
    "hydrological_directional_path": "directional_hydrological_encoding_branch",
    "global_topology_structural_path": "global_topology_interaction_branch",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    targets = {}
    inputs = {}
    for path in args.reports:
        path = path.resolve(strict=True)
        report = json.loads(path.read_bytes())
        if report.get("method") != "Candidate-scale-aware dual-path HydroTPC":
            raise ValueError(f"Unexpected method report: {path}")
        if report.get("seeds") != EXPECTED_SEEDS:
            raise ValueError(f"Formal seed protocol differs: {path}")
        inputs[path.name + ":" + sha(path)[:12]] = sha(path)
        for key, result in report["results"].items():
            if result["target"] in targets:
                raise ValueError(f"Duplicate target: {result['target']}")
            anchor = result["missing_summary_percent"]["global_topology_anchor"]
            hydro = result["missing_summary_percent"]["HydroTPC_scale_aware"]
            targets[result["target"]] = {
                "report_key": key,
                "candidate_count": result["candidate_count"],
                "selected_branch": PATH_NAMES[result["selected_path"]],
                "coverage_consistency": result["coverage_consistency_enabled"],
                "cross_source_stability": result["source_consistency_enabled"],
                "global_topology_anchor_percent": anchor,
                "HydroTPC_percent": hydro,
                "delta_pp": result["delta_vs_global_topology_anchor_pp"],
                "paired_seed_statistics": result["paired_seed_statistics"],
            }
    ordered = dict(sorted(targets.items(), key=lambda item: item[1]["candidate_count"]))
    output = {
        "method": "HydroTPC",
        "full_name": "Hydrological Topology-aware Propagation and Consistency Network",
        "scope": "Locked ten-seed candidate-scale evidence",
        "formal_seeds": EXPECTED_SEEDS,
        "candidate_scale_threshold": 200,
        "source_gain_cv_limit": 0.75,
        "input_report_sha256": inputs,
        "targets": ordered,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if args.output.exists() and args.output.read_bytes() != content:
        raise ValueError(f"Existing evidence differs: {args.output}")
    args.output.write_bytes(content)
    print("HYDROTPC_EVIDENCE_COMPLETE", len(ordered), args.output, flush=True)


if __name__ == "__main__":
    main()
