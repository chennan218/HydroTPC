#!/usr/bin/env python3
"""Independent, read-only scoring audit for the ten-seed 688 rerun."""
import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, f1_score

BASE = Path(__file__).resolve().parent
ROOT = BASE / "audit_rerun_688/HydroTPC_Archives/unified_midscale_rerun_20261127"
OLD = BASE / "audit_unified_midscale_summary"
TARGET = (BASE / "audit_rerun_688/releases/HydroTPC_evidence_20261122/"
          "HydroTPC_Evidence/data/CN_HYBAS_4060000880.npz")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name, root=None):
    root = ROOT if root is None else root
    return json.loads((root / name).read_text())


def score(y, w, z, th):
    return {"macro_f1": float(100 * f1_score(y, z >= th, average="macro",
                                               sample_weight=w, zero_division=0)),
            "ap": float(100 * average_precision_score(y, z, sample_weight=w))}


def matched_threshold(z, k, reference):
    ordered = z[np.argsort(-z, kind="stable")]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    choices = np.r_[np.nextafter(ordered[0], np.inf), ordered[ends]]
    counts = np.r_[0, ends + 1]
    ix = np.lexsort((np.abs(choices - reference), np.abs(counts - k)))[0]
    return float(choices[ix]), int(counts[ix])


def close(x, y, label, tolerance=1e-10):
    err = abs(float(x) - float(y))
    if err > tolerance:
        raise AssertionError(f"{label}: {x} != {y} (error {err})")
    return err


def paired_stats(per_seed, metric, rng):
    anchor = np.array([r["GraphGPS_anchor"][metric] for r in per_seed.values()])
    hydro = np.array([r["HydroTPC_source_consistent"][metric] for r in per_seed.values()])
    d = hydro - anchor
    bootstrap = d[rng.integers(0, len(d), (200000, len(d)))].mean(axis=1)
    return {"mean_delta_pp": float(d.mean()), "median_delta_pp": float(np.median(d)),
            "bootstrap_95_percent_ci_pp": [float(x) for x in np.quantile(bootstrap, [.025, .975])],
            "paired_t_two_sided_p": float(ttest_rel(hydro, anchor).pvalue),
            # Zero difference: use the approximation recorded by the formal run.
            "wilcoxon_two_sided_p": float(wilcoxon(d, method="approx").pvalue),
            "positive_seed_count": int((d > 0).sum()),
            "zero_seed_count": int((d == 0).sum()),
            "negative_seed_count": int((d < 0).sum())}


def main():
    global ROOT, OLD, TARGET
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT)
    parser.add_argument('--old-summary',type=Path,default=OLD)
    parser.add_argument('--target',type=Path,default=TARGET)
    parser.add_argument('--output',type=Path,default=BASE/'HydroTPC_688_Rerun_Independent_Audit_20261127.json')
    args=parser.parse_args()
    ROOT=args.run;OLD=args.old_summary;TARGET=args.target
    protocol = read("PROTOCOL.json")
    seal = read("PREDICTIONS_LOCKED.json")
    calibration = read("COUNT_PRESERVING_THRESHOLDS.json")
    decision = read("SOURCE_CONSISTENCY_DECISION.json")
    route = read("SCALE_AWARE_ROUTE_DECISION.json")
    count_report = read("COUNT_PRESERVING_CALIBRATION_REPORT.json")
    source_report = read("SOURCE_CONSISTENCY_GUARD_REPORT.json")
    route_report = read("SCALE_AWARE_ROUTING_REPORT.json")
    evidence = read("UNIFIED_MIDSCALE_EVIDENCE.json")
    old_count = read("COUNT_PRESERVING_THRESHOLDS.json", OLD)
    old_source = read("SOURCE_CONSISTENCY_GUARD_REPORT.json", OLD)
    old_route = read("SCALE_AWARE_ROUTING_REPORT.json", OLD)

    assert sha(TARGET) == protocol["targets"]["midscale_external"]["sha256"]
    assert seal["protocol_sha256"] == sha(ROOT / "PROTOCOL.json")
    assert calibration["prediction_lock_sha256"] == sha(ROOT / "PREDICTIONS_LOCKED.json")
    assert route["protocol_sha256"] == sha(ROOT / "PROTOCOL.json")
    assert seal["target_labels_read"] is False and seal["target_weights_read"] is False
    assert calibration["target_labels_read"] is False and calibration["target_weights_read"] is False
    assert route["target_labels_read"] is False and route["score_reports_read"] is False
    assert decision["target_reports_read"] is False
    for stem, expected in [("prediction_lock", "PREDICTIONS_LOCKED.json"),
                           ("calibration_lock", "COUNT_PRESERVING_THRESHOLDS.json"),
                           ("source_decision", "SOURCE_CONSISTENCY_DECISION.json"),
                           ("route_decision", "SCALE_AWARE_ROUTE_DECISION.json"),
                           ("final_report", "SCALE_AWARE_ROUTING_REPORT.json")]:
        assert evidence[f"{stem}_sha256"] == sha(ROOT / expected)
    assert route_report["source_consistency_report_sha256"] == sha(ROOT / "SOURCE_CONSISTENCY_GUARD_REPORT.json")
    assert source_report["count_preserving_report_sha256"] == sha(ROOT / "COUNT_PRESERVING_CALIBRATION_REPORT.json")
    assert count_report["threshold_lock_sha256"] == sha(ROOT / "COUNT_PRESERVING_THRESHOLDS.json")

    with np.load(TARGET, allow_pickle=False) as a:
        keep = a["candidate_year"] == 2015
        ids = a["candidate_ids"][keep].astype(str)
        y = a["labels"][keep].astype(int)
        w = a["weights"][keep].astype(float)
    assert len(ids) == 688 and np.isin(y, [0, 1]).all() and np.all(w > 0)
    assert route["targets"]["midscale_external"]["candidate_count"] == 688
    assert route["targets"]["midscale_external"]["selected_path"] == "global_topology_structural_path"

    independent = {}
    cell_count = 0
    max_error = 0.0
    threshold_count = 0
    prediction_hash_match_old = 0
    source_on = 0
    for seed in protocol["seeds"]:
        seedstr = str(seed)
        folder = ROOT / f"seed{seed}/midscale_external"
        lp, npz = folder / "PREDICTION_LOCK.json", folder / "PREDICTIONS.npz"
        lock = json.loads(lp.read_text())
        assert seal["tasks"][f"midscale_external/{seed}"] == sha(lp)
        assert lock["prediction_sha256"] == sha(npz)
        assert lock["target_sha256"] == sha(TARGET) and lock["target_labels_read"] is False
        prediction_hash_match_old += (lock["prediction_sha256"] == old_count["targets"]["midscale_external"][seedstr]["prediction_sha256"])
        with np.load(npz, allow_pickle=False) as a:
            assert np.array_equal(a["ids"], ids)
            z, th, cases = a["logits"], a["thresholds"], a["cases"]
        assert z.shape == (5, 3, 688) and th.shape == (5, 4) and cases.shape == (5, 2)
        assert np.isfinite(z).all() and np.isfinite(th).all()
        rows = []
        enabled = decision["decisions"][seedstr]["structural_residual_enabled"]
        source_on += int(enabled)
        for i, (removal, mask_seed) in enumerate(cases):
            locked = calibration["targets"]["midscale_external"][seedstr]["rows"][i]
            assert locked["removal"] == float(removal) and locked["mask_seed"] == int(mask_seed)
            k = int(np.count_nonzero(z[i, 0] >= th[i, 0]))
            threshold, achieved = matched_threshold(z[i, 1], k, th[i, 1])
            assert locked["anchor_positive_count"] == k
            assert locked["count_matched_achieved"] == achieved
            close(locked["count_matched_threshold"], threshold, "count threshold", 0)
            threshold_count += 1
            arm = {"GraphGPS_anchor": score(y, w, z[i, 0], th[i, 0]),
                   "residual_fixed_threshold": score(y, w, z[i, 1], th[i, 1]),
                   "residual_count_preserving": score(y, w, z[i, 1], threshold)}
            chosen = arm["residual_count_preserving"] if enabled else arm["GraphGPS_anchor"]
            reported_count = count_report["results"]["midscale_external"]["per_seed_and_layout"][seedstr][i]["scores"]
            reported_source = source_report["results"]["midscale_external"]["per_seed_and_layout"][seedstr][i]["scores"]
            reported_route = route_report["results"]["midscale_external"]["per_seed_and_layout"][seedstr][i]["scores"]
            for name, result in arm.items():
                for metric, value in result.items():
                    max_error = max(max_error, close(value, reported_count[name][metric], f"count {seed}/{i}/{name}/{metric}"))
                    cell_count += 1
            for name, result in [("GraphGPS_anchor", arm["GraphGPS_anchor"]),
                                 ("HydroTPC_source_consistent", chosen)]:
                for metric, value in result.items():
                    max_error = max(max_error, close(value, reported_source[name][metric], f"source {seed}/{i}/{name}/{metric}"))
                    cell_count += 1
            for name, result in [("global_topology_anchor", arm["GraphGPS_anchor"]),
                                 ("HydroTPC_scale_aware", chosen)]:
                for metric, value in result.items():
                    max_error = max(max_error, close(value, reported_route[name][metric], f"route {seed}/{i}/{name}/{metric}"))
                    cell_count += 1
            rows.append((float(removal), arm["GraphGPS_anchor"], chosen))
        independent[seedstr] = {
            arm: {m: float(np.mean([row[j][m] for row in rows if row[0] != 0]))
                  for m in ("macro_f1", "ap")}
            for arm, j in [("GraphGPS_anchor", 1), ("HydroTPC_source_consistent", 2)]}
        reported_seed = source_report["results"]["midscale_external"]["missing_per_seed_percent"][seedstr]
        for arm in independent[seedstr]:
            for m, value in independent[seedstr][arm].items():
                max_error = max(max_error, close(value, reported_seed[arm][m], f"seed {seed}/{arm}/{m}"))
                cell_count += 1

    new = route_report["results"]["midscale_external"]
    old = old_route["results"]["midscale_external"]
    summary = {}
    rng = np.random.default_rng(20261120)
    for metric in ("macro_f1", "ap"):
        gps = float(np.mean([r["GraphGPS_anchor"][metric] for r in independent.values()]))
        hydro = float(np.mean([r["HydroTPC_source_consistent"][metric] for r in independent.values()]))
        close(gps, new["missing_summary_percent"]["global_topology_anchor"][metric], "mean anchor")
        close(hydro, new["missing_summary_percent"]["HydroTPC_scale_aware"][metric], "mean HydroTPC")
        s = paired_stats(independent, metric, rng)
        for key, value in s.items():
            if isinstance(value, list):
                for i, part in enumerate(value):
                    close(part, new["paired_seed_statistics"][metric][key][i], f"stat {metric}/{key}/{i}")
            else:
                close(value, new["paired_seed_statistics"][metric][key], f"stat {metric}/{key}")
        summary[metric] = {"anchor": gps, "hydrotpc": hydro, "gain_pp": hydro - gps,
                           "rerun_minus_legacy_hydrotpc_pp": hydro - old["missing_summary_percent"]["HydroTPC_scale_aware"][metric],
                           "legacy_hydrotpc": old["missing_summary_percent"]["HydroTPC_scale_aware"][metric],
                           "statistics": new["paired_seed_statistics"][metric]}
    diff_old = {m: summary[m]["rerun_minus_legacy_hydrotpc_pp"] for m in summary}
    result = {"status": "PASS", "archive_sha256": "f51a8ad9b250f7e50ff54783a814e9651723c2cfe7b1b5492887d6c20b3043c9",
              "frozen_target_sha256": sha(TARGET), "candidate_count": len(y),
              "positive_count": int(y.sum()), "negative_count": int((1-y).sum()),
              "seed_count": len(protocol["seeds"]), "task_locks_verified": len(protocol["seeds"]),
              "label_free_thresholds_independently_recomputed": threshold_count,
              "score_cells_independently_recomputed": cell_count,
              "max_absolute_score_discrepancy_pp": max_error,
              "source_consistency_enabled_seeds": source_on,
              "old_prediction_sha256_matches": prediction_hash_match_old,
              "summary_percent": summary, "rerun_minus_legacy_pp": diff_old,
              "historical_raw_predictions_recovered": False,
              "scope": "New replay on the same frozen target and expert-checkpoint hashes; it does not recover historical raw prediction bytes."}
    output = args.output
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("summary_percent",)}, indent=2))
    for metric, d in summary.items():
        print(metric, "anchor", d["anchor"], "hydrotpc", d["hydrotpc"], "gain", d["gain_pp"],
              "legacy_difference", d["rerun_minus_legacy_hydrotpc_pp"])


if __name__ == "__main__":
    main()
