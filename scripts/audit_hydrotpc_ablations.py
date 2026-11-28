"""Build locked HydroTPC ablations from existing ten-seed prediction reports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = [42, 142, 242, 342, 442, 542, 642, 742, 842, 942]
METRICS = ("macro_f1", "ap")
VARIANTS = (
    "HydroTPC_full",
    "without_directional_hydrological_encoding",
    "without_candidate_scale_coordination",
    "without_dual_consistency_control",
    "without_candidate_coverage_consistency",
    "without_cross_source_stability",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lock(path, content):
    if path.exists():
        require(path.read_bytes() == content, f"Locked output differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def one_key(mapping, suffix):
    keys = [key for key in mapping if key.endswith(suffix)]
    require(len(keys) == 1, f"Expected one score arm ending in {suffix!r}")
    return keys[0]


def index_rows(report_target, score_arm):
    result = {}
    for seed, rows in report_target["per_seed_and_layout"].items():
        for row in rows:
            key = (str(seed), float(row["removal"]), int(row["mask_seed"]))
            result[key] = row["scores"][score_arm]
    return result


def parse_run(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("run must be NAME=/absolute/output/directory")
    name, raw = value.split("=", 1)
    path = Path(raw).resolve()
    if not name or not path.is_dir():
        raise argparse.ArgumentTypeError(f"invalid run: {value}")
    return name, path


def load_run(name, root):
    representation_reports = list(root.glob("*REPRESENTATION_RESIDUAL_REPORT.json"))
    require(len(representation_reports) == 1, f"Missing or ambiguous representation report: {root}")
    files = {
        "scale": root / "SCALE_AWARE_ROUTING_REPORT.json",
        "representation": representation_reports[0],
        "coverage": root / "COUNT_PRESERVING_CALIBRATION_REPORT.json",
        "stability_decision": root / "SOURCE_CONSISTENCY_DECISION.json",
        "stability": root / "SOURCE_CONSISTENCY_GUARD_REPORT.json",
    }
    require(all(path.is_file() for path in files.values()), f"Incomplete locked evidence: {root}")
    documents = {key: read(path) for key, path in files.items()}
    scale_targets = documents["scale"]["results"]
    require(len(scale_targets) == 1, f"Expected one target in {root}")
    target_key, scale = next(iter(scale_targets.items()))
    representation = documents["representation"]["results"][target_key]
    coverage = documents["coverage"]["results"][target_key]
    stability = documents["stability"]["results"][target_key]
    require(documents["scale"]["seeds"] == documents["representation"]["seeds"] == SEEDS,
            f"Formal seed protocol differs: {root}")

    scale_example = next(iter(scale["per_seed_and_layout"].values()))[0]["scores"]
    anchor_arm = "global_topology_anchor"
    full_arm = "HydroTPC_scale_aware"
    require(anchor_arm in scale_example and full_arm in scale_example, "Malformed final scale report")
    representation_example = next(iter(representation["per_seed_and_layout"].values()))[0]["scores"]
    raw_anchor_arm = one_key(representation_example, "_anchor")
    raw_structural_arm = "HydroTPC_representation_residual"
    require(raw_structural_arm in representation_example, "Missing structural representation arm")
    coverage_arm = "residual_count_preserving"
    stability_arm = "HydroTPC_source_consistent"

    final_scores = index_rows(scale, full_arm)
    anchor_scores = index_rows(scale, anchor_arm)
    forced_global_scores = index_rows(stability, stability_arm)
    raw_scores = index_rows(representation, raw_structural_arm)
    raw_anchor_scores = index_rows(representation, raw_anchor_arm)
    coverage_scores = index_rows(coverage, coverage_arm)
    require(set(final_scores) == set(anchor_scores) == set(forced_global_scores)
            == set(raw_scores) == set(raw_anchor_scores) == set(coverage_scores),
            f"Prediction cases differ: {root}")

    large = scale["selected_path"] == "global_topology_structural_path"
    enabled = {seed: documents["stability_decision"]["decisions"][seed]
               ["structural_residual_enabled"] for seed in map(str, SEEDS)}
    cases = {}
    for key in final_scores:
        seed, removal, mask = key
        without_coverage = (raw_scores[key] if enabled[seed] else raw_anchor_scores[key]) if large \
                           else final_scores[key]
        without_dual_consistency = raw_scores[key] if large else final_scores[key]
        without_stability = coverage_scores[key] if large else final_scores[key]
        cases[key] = {
            "HydroTPC_full": final_scores[key],
            "without_directional_hydrological_encoding": anchor_scores[key],
            "without_candidate_scale_coordination": forced_global_scores[key],
            "without_dual_consistency_control": without_dual_consistency,
            "without_candidate_coverage_consistency": without_coverage,
            "without_cross_source_stability": without_stability,
        }

    per_seed = {}
    for seed in map(str, SEEDS):
        selected = [scores for (s, removal, _), scores in cases.items()
                    if s == seed and removal != 0]
        per_seed[seed] = {
            variant: {metric: float(np.mean([row[variant][metric] for row in selected]))
                      for metric in METRICS}
            for variant in VARIANTS
        }
    means = {
        variant: {metric: float(np.mean([row[variant][metric] for row in per_seed.values()]))
                  for metric in METRICS}
        for variant in VARIANTS
    }
    full = means["HydroTPC_full"]
    contribution = {
        variant: {metric: full[metric] - means[variant][metric] for metric in METRICS}
        for variant in VARIANTS if variant != "HydroTPC_full"
    }
    return {
        "run_name": name,
        "target": scale["target"],
        "candidate_count": scale["candidate_count"],
        "selected_branch": ("global_topology_interaction_branch" if large
                            else "directional_hydrological_encoding_branch"),
        "missing_summary_percent": means,
        "module_contribution_pp": contribution,
        "missing_per_seed_percent": per_seed,
        "input_sha256": {key: sha(path) for key, path in files.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=parse_run, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(len(args.run) == 3 and len({name for name, _ in args.run}) == 3,
            "Supply exactly three uniquely named formal runs")
    targets = [load_run(name, root) for name, root in args.run]
    require(len({target["target"] for target in targets}) == 3, "Targets must be unique")
    targets.sort(key=lambda target: target["candidate_count"])

    macro = {
        variant: {metric: float(np.mean([
            target["missing_summary_percent"][variant][metric] for target in targets]))
            for metric in METRICS}
        for variant in VARIANTS
    }
    full = macro["HydroTPC_full"]
    report = {
        "method": "HydroTPC",
        "full_name": "Hydrological Topology-aware Propagation and Consistency Network",
        "scope": "Locked ablations reconstructed from identical ten-seed predictions",
        "formal_seeds": SEEDS,
        "variants": list(VARIANTS),
        "targets": {target["target"]: target for target in targets},
        "cross_target_macro_average_percent": macro,
        "cross_target_module_contribution_pp": {
            variant: {metric: full[metric] - macro[variant][metric] for metric in METRICS}
            for variant in VARIANTS if variant != "HydroTPC_full"
        },
    }
    json_path = args.output.with_suffix(".json")
    csv_path = args.output.with_suffix(".csv")
    lock(json_path, (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
    rows = []
    for target in targets:
        for variant in VARIANTS:
            values = target["missing_summary_percent"][variant]
            contribution = target["module_contribution_pp"].get(variant, {m: 0. for m in METRICS})
            rows.append({
                "target": target["target"], "candidate_count": target["candidate_count"],
                "selected_branch": target["selected_branch"], "variant": variant,
                "macro_f1_percent": values["macro_f1"], "ap_percent": values["ap"],
                "macro_f1_contribution_pp": contribution["macro_f1"],
                "ap_contribution_pp": contribution["ap"],
            })
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    lock(csv_path, stream.getvalue().encode())
    print("HYDROTPC_ABLATION_EVIDENCE_COMPLETE", len(targets), json_path, csv_path, flush=True)


if __name__ == "__main__":
    main()
