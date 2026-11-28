"""Route HydroTPC by label-free candidate-set scale before reading target reports."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

MIN_STABLE_CANDIDATES = 200
METRICS = ("macro_f1", "ap")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def lock(path, record):
    path = Path(path)
    content = (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if path.exists():
        require(path.read_bytes() == content, f"Locked file differs: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def prepare_route(out, protocol):
    """Read candidate years only and lock the route before opening score reports."""
    targets = {}
    for key, spec in protocol["targets"].items():
        path = Path(spec["path"])
        require(sha(path) == spec["sha256"], f"Target changed: {key}")
        with np.load(path, allow_pickle=False) as arrays:
            candidate_count = int((arrays["candidate_year"] == 2015).sum())
        require(candidate_count > 0, f"Empty evaluation cohort: {key}")
        large = candidate_count >= MIN_STABLE_CANDIDATES
        targets[key] = {
            "target": spec["target"],
            "target_sha256": spec["sha256"],
            "candidate_count": candidate_count,
            "selected_path": "global_topology_structural_path" if large
                             else "hydrological_directional_path",
            "coverage_consistency_enabled": large,
            "source_consistency_enabled": large,
        }
    decision = {
        "rule": "Use coverage- and source-consistency controls only when the evaluation cohort "
                "contains at least 200 candidates; otherwise use the hydrological directional path.",
        "candidate_threshold": MIN_STABLE_CANDIDATES,
        "derivation": "Rounded from n >= ln(2/0.05)/(2*0.1^2) = 184.44, the DKW/Hoeffding "
                      "sample-size requirement for an empirical proportion error at most 0.1 "
                      "with at least 95% confidence.",
        "target_labels_read": False,
        "score_reports_read": False,
        "protocol_sha256": sha(out / "PROTOCOL.json"),
        "targets": targets,
    }
    lock(out / "SCALE_AWARE_ROUTE_DECISION.json", decision)
    return decision


def paired_statistics(per_seed):
    result = {}
    rng = np.random.default_rng(20261120)
    for metric in METRICS:
        anchor = np.asarray([row["global_topology_anchor"][metric] for row in per_seed.values()])
        selected = np.asarray([row["HydroTPC_scale_aware"][metric] for row in per_seed.values()])
        delta = selected - anchor
        bootstrap = delta[rng.integers(0, len(delta), (200000, len(delta)))].mean(axis=1)
        result[metric] = {
            "mean_delta_pp": float(delta.mean()),
            "median_delta_pp": float(np.median(delta)),
            "bootstrap_95_percent_ci_pp": [float(x) for x in np.quantile(bootstrap, [.025, .975])],
            "paired_t_two_sided_p": float(ttest_rel(selected, anchor).pvalue),
            "wilcoxon_two_sided_p": float(wilcoxon(delta).pvalue),
            "positive_seed_count": int((delta > 0).sum()),
            "zero_seed_count": int((delta == 0).sum()),
            "negative_seed_count": int((delta < 0).sum()),
        }
    return result


def evaluate(out, decision):
    representation_path = out / "GRAPHGPS_REPRESENTATION_RESIDUAL_REPORT.json"
    consistency_path = out / "SOURCE_CONSISTENCY_GUARD_REPORT.json"
    require(consistency_path.is_file(),
            "Complete coverage and source-consistency stages first")
    representation = read(representation_path) if representation_path.is_file() else None
    consistency = read(consistency_path)
    if representation is not None:
        require(representation["seeds"] == consistency["seeds"], "Seed protocol differs")
    results = {}
    for key, route in decision["targets"].items():
        raw = representation["results"][key] if representation is not None else None
        guarded = consistency["results"][key]
        small = route["selected_path"] == "hydrological_directional_path"
        require(not small or raw is not None,
                "Small-path routing requires the directional reference report")
        layouts, per_seed = {}, {}
        for seed in map(str, consistency["seeds"]):
            guarded_rows = guarded["per_seed_and_layout"][seed]
            raw_rows = raw["per_seed_and_layout"][seed] if raw is not None else None
            if raw_rows is not None:
                require(len(raw_rows) == len(guarded_rows), "Case count differs")
            converted = []
            pairs = zip(raw_rows, guarded_rows) if raw_rows is not None else ((None, row) for row in guarded_rows)
            for original, stable in pairs:
                if original is not None:
                    require(original["removal"] == stable["removal"]
                            and original["mask_seed"] == stable["mask_seed"], "Case order differs")
                case = original if original is not None else stable
                anchor = stable["scores"]["GraphGPS_anchor"]
                selected = (original["scores"]["HydroTPC_frozen_reference"] if small
                            else stable["scores"]["HydroTPC_source_consistent"])
                converted.append({
                    "removal": case["removal"], "mask_seed": case["mask_seed"],
                    "scores": {"global_topology_anchor": anchor,
                               "HydroTPC_scale_aware": selected},
                })
            layouts[seed] = converted
            missing = [row for row in converted if row["removal"] != 0]
            per_seed[seed] = {
                arm: {metric: float(np.mean([row["scores"][arm][metric] for row in missing]))
                      for metric in METRICS}
                for arm in ("global_topology_anchor", "HydroTPC_scale_aware")
            }
        means = {
            arm: {metric: float(np.mean([row[arm][metric] for row in per_seed.values()]))
                  for metric in METRICS}
            for arm in ("global_topology_anchor", "HydroTPC_scale_aware")
        }
        results[key] = {
            **route,
            "missing_summary_percent": means,
            "delta_vs_global_topology_anchor_pp": {
                metric: means["HydroTPC_scale_aware"][metric]
                        - means["global_topology_anchor"][metric] for metric in METRICS},
            "paired_seed_statistics": paired_statistics(per_seed),
            "missing_per_seed_percent": per_seed,
            "per_seed_and_layout": layouts,
        }
    report = {
        "method": "Candidate-scale-aware dual-path HydroTPC",
        "scope": "Development diagnostic. The scale route was locked from candidate count before score reports were read.",
        "route_decision_sha256": sha(out / "SCALE_AWARE_ROUTE_DECISION.json"),
        "representation_report_sha256": sha(representation_path) if representation_path.is_file() else None,
        "source_consistency_report_sha256": sha(consistency_path),
        "seeds": consistency["seeds"],
        "results": results,
    }
    lock(out / "SCALE_AWARE_ROUTING_REPORT.json", report)
    print("SCALE_AWARE_ROUTING_COMPLETE", len(results),
          out / "SCALE_AWARE_ROUTING_REPORT.json", flush=True)
    for key, target in results.items():
        print("SCALE_AWARE_RESULT", key, target["selected_path"],
              target["missing_summary_percent"],
              target["delta_vs_global_topology_anchor_pp"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path,
                        default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--action", choices=("lock", "evaluate", "full"), default="full")
    args = parser.parse_args()
    out = (args.out or args.project / "outputs/hydrotpc_liao_frozen_confirmation_formal10").resolve()
    protocol = read(out / "PROTOCOL.json")
    if args.action in ("lock", "full"):
        decision = prepare_route(out, protocol)
    else:
        decision = read(out / "SCALE_AWARE_ROUTE_DECISION.json")
    if args.action in ("evaluate", "full"):
        evaluate(out, decision)


if __name__ == "__main__":
    main()
