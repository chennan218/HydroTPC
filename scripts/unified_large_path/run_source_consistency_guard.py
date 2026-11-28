"""Apply a source-only cross-domain consistency guard to structural residuals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

CV_LIMIT = 0.75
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


def basin_ap_gains(selection):
    basins = sorted({row["basin"] for row in selection["off"]["rows"]})
    require(len(basins) == 4, "Expected four source domains")
    result = {}
    for basin in basins:
        off = [row["ap"] for row in selection["off"]["rows"]
               if row["basin"] == basin and row["removal"] != 0]
        on = [row["ap"] for row in selection["on"]["rows"]
              if row["basin"] == basin and row["removal"] != 0]
        require(len(off) == len(on) and len(off) > 0, "Malformed source validation rows")
        result[basin] = float(np.mean(on) - np.mean(off))
    return result


def prepare_decisions(out, seeds):
    """Lock decisions using source records before opening any target report."""
    decisions = {}
    for seed in seeds:
        path = out / f"seed{seed}" / "SOURCE_SELECTION.json"
        selection = read(path)
        gains = basin_ap_gains(selection)
        values = np.asarray(list(gains.values()), dtype=float)
        require(np.isfinite(values).all() and (values > 0).all(),
                f"Nonpositive or invalid source AP gain: seed {seed}")
        cv = float(values.std(ddof=0) / values.mean())
        decisions[str(seed)] = {
            "selected_step": int(selection["step"]),
            "source_selection_sha256": sha(path),
            "source_missing_ap_gain_pp": gains,
            "source_ap_gain_mean_pp": float(values.mean()),
            "source_ap_gain_std_pp": float(values.std(ddof=0)),
            "source_ap_gain_cv": cv,
            "structural_residual_enabled": bool(cv <= CV_LIMIT),
        }
    record = {
        "rule": "Enable the structural residual only when the population coefficient of variation "
                "of its four source-domain missing-view AP gains is at most 0.75.",
        "cv_limit": CV_LIMIT,
        "target_reports_read": False,
        "seeds": list(seeds),
        "decisions": decisions,
    }
    lock(out / "SOURCE_CONSISTENCY_DECISION.json", record)
    return record


def paired_statistics(per_seed):
    result = {}
    rng = np.random.default_rng(20261120)
    for metric in METRICS:
        anchor = np.asarray([row["GraphGPS_anchor"][metric] for row in per_seed.values()])
        selected = np.asarray([row["HydroTPC_source_consistent"][metric] for row in per_seed.values()])
        delta = selected - anchor
        bootstrap = delta[rng.integers(0, len(delta), (200000, len(delta)))].mean(axis=1)
        try:
            wilcoxon_two_sided = float(wilcoxon(delta).pvalue)
            wilcoxon_greater = float(wilcoxon(delta, alternative="greater").pvalue)
        except ValueError:
            wilcoxon_two_sided = wilcoxon_greater = 1.0
        result[metric] = {
            "mean_delta_pp": float(delta.mean()),
            "median_delta_pp": float(np.median(delta)),
            "bootstrap_95_percent_ci_pp": [float(x) for x in np.quantile(bootstrap, [.025, .975])],
            "paired_t_two_sided_p": float(ttest_rel(selected, anchor).pvalue),
            "wilcoxon_two_sided_p": wilcoxon_two_sided,
            "wilcoxon_greater_p": wilcoxon_greater,
            "positive_seed_count": int((delta > 0).sum()),
            "zero_seed_count": int((delta == 0).sum()),
            "negative_seed_count": int((delta < 0).sum()),
        }
    return result


def evaluate(out, decisions):
    count_path = out / "COUNT_PRESERVING_CALIBRATION_REPORT.json"
    require(count_path.is_file(), "Run count-preserving calibration first")
    source_report = read(count_path)
    results = {}
    for key, target in source_report["results"].items():
        by_seed, layouts = {}, {}
        for seed, rows in target["per_seed_and_layout"].items():
            enabled = decisions["decisions"][seed]["structural_residual_enabled"]
            selected_arm = "residual_count_preserving" if enabled else "GraphGPS_anchor"
            converted = []
            for row in rows:
                scores = row["scores"]
                converted.append({
                    "removal": row["removal"], "mask_seed": row["mask_seed"],
                    "structural_residual_enabled": enabled,
                    "scores": {
                        "GraphGPS_anchor": scores["GraphGPS_anchor"],
                        "HydroTPC_source_consistent": scores[selected_arm],
                    },
                })
            layouts[seed] = converted
            missing = [row for row in converted if row["removal"] != 0]
            by_seed[seed] = {
                arm: {metric: float(np.mean([row["scores"][arm][metric] for row in missing]))
                      for metric in METRICS}
                for arm in ("GraphGPS_anchor", "HydroTPC_source_consistent")
            }
        means = {
            arm: {metric: float(np.mean([row[arm][metric] for row in by_seed.values()]))
                  for metric in METRICS}
            for arm in ("GraphGPS_anchor", "HydroTPC_source_consistent")
        }
        delta = {metric: means["HydroTPC_source_consistent"][metric]
                         - means["GraphGPS_anchor"][metric] for metric in METRICS}
        results[key] = {
            "target": target["target"],
            "missing_summary_percent": means,
            "delta_vs_global_topology_anchor_pp": delta,
            "paired_seed_statistics": paired_statistics(by_seed),
            "missing_per_seed_percent": by_seed,
            "per_seed_and_layout": layouts,
        }
    report = {
        "method": "HydroTPC source-domain-consistent structural residual",
        "scope": "Development diagnostic. The source-only CV rule was locked before this script read target reports.",
        "source_consistency_decision_sha256": sha(out / "SOURCE_CONSISTENCY_DECISION.json"),
        "count_preserving_report_sha256": sha(count_path),
        "seeds": source_report["seeds"],
        "results": results,
    }
    lock(out / "SOURCE_CONSISTENCY_GUARD_REPORT.json", report)
    print("SOURCE_CONSISTENCY_GUARD_COMPLETE", len(results),
          out / "SOURCE_CONSISTENCY_GUARD_REPORT.json", flush=True)
    for key, target in results.items():
        print("SOURCE_CONSISTENCY_RESULT", key, target["missing_summary_percent"],
              target["delta_vs_global_topology_anchor_pp"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path,
                        default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--action", choices=("lock", "evaluate", "full"), default="full")
    args = parser.parse_args()
    out = (args.out or args.project / "outputs/graphgps_representation_residual_formal10").resolve()
    protocol = read(out / "PROTOCOL.json")
    if args.action in ("lock", "full"):
        decisions = prepare_decisions(out, protocol["seeds"])
    else:
        decisions = read(out / "SOURCE_CONSISTENCY_DECISION.json")
    if args.action in ("evaluate", "full"):
        evaluate(out, decisions)


if __name__ == "__main__":
    main()
