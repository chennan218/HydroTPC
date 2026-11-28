#!/usr/bin/env python3
"""Lock label-free thresholds, then score the 0.3/0.5/0.7/0.8 curve."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


METRICS = ("macro_f1", "ap", "mcc", "balanced_accuracy")
ARMS = ("GraphGPS_anchor", "HydroTPC_scale_aware")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_text(encoding="utf-8") == content,
                f"Existing sensitivity output differs: {path}")
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def fixed_json(path, record):
    fixed_text(path, json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def matched_threshold(logits, target_count, reference):
    order = np.argsort(-logits, kind="stable")
    sorted_logits = logits[order]
    ends = np.flatnonzero(np.r_[sorted_logits[1:] != sorted_logits[:-1], True])
    thresholds = np.r_[np.nextafter(sorted_logits[0], np.inf), sorted_logits[ends]]
    counts = np.r_[0.0, ends + 1.0]
    objective = np.stack((np.abs(counts - target_count),
                          np.abs(thresholds - reference)), axis=1)
    chosen = int(np.lexsort((objective[:, 1], objective[:, 0]))[0])
    return float(thresholds[chosen]), int(round(counts[chosen]))


def lock_thresholds(sensitivity):
    protocol_path = sensitivity / "SENSITIVITY_PROTOCOL.json"
    seal_path = sensitivity / "SENSITIVITY_PREDICTIONS_LOCKED.json"
    protocol, seal = read(protocol_path), read(seal_path)
    require(seal["sensitivity_protocol_sha256"] == sha(protocol_path) and
            seal["target_labels_read"] is False and seal["target_weights_read"] is False,
            "Sensitivity prediction seal lineage failed")
    target = protocol["target"]
    target_path = Path(target["path"])
    require(sha(target_path) == target["sha256"], "Sensitivity target changed")
    # Candidate identity only: supervision arrays remain unopened until this lock exists.
    with np.load(target_path, allow_pickle=False) as arrays:
        valid = arrays["candidate_year"] == 2015
        ids = arrays["candidate_ids"][valid].astype(str)
    targets = {}
    for seed in protocol["seeds"]:
        folder = sensitivity / f"seed{seed}" / protocol["target_key"]
        prediction = folder / "SENSITIVITY_PREDICTIONS.npz"
        lock_path = folder / "SENSITIVITY_PREDICTION_LOCK.json"
        item = read(lock_path)
        require(seal["tasks"][str(seed)] == sha(lock_path) and
                item["prediction_sha256"] == sha(prediction),
                f"Sensitivity prediction lineage failed: seed {seed}")
        with np.load(prediction, allow_pickle=False) as saved:
            require(np.array_equal(saved["ids"].astype(str), ids), "Candidate order changed")
            logits, thresholds, cases = saved["logits"], saved["thresholds"], saved["cases"]
            sources = saved["threshold_source_removals"]
        require(logits.shape == (4, 3, len(ids)) and thresholds.shape == (4, 4) and
                cases.shape == (4, 2) and sources.shape == (4,),
                "Unexpected sensitivity prediction layout")
        rows = []
        for index, (removal, mask) in enumerate(cases):
            anchor, residual = logits[index, 0], logits[index, 1]
            anchor_threshold = float(thresholds[index, 0])
            residual_reference = float(thresholds[index, 1])
            anchor_count = int((anchor >= anchor_threshold).sum())
            count_threshold, achieved = matched_threshold(
                residual, anchor_count, residual_reference)
            rows.append({
                "removal": float(removal), "mask_seed": int(mask),
                "source_threshold_removal": float(sources[index]),
                "anchor_threshold": anchor_threshold,
                "residual_reference_threshold": residual_reference,
                "anchor_positive_count": anchor_count,
                "count_matched_threshold": count_threshold,
                "count_matched_achieved": achieved,
            })
        targets[str(seed)] = {"prediction_sha256": sha(prediction), "rows": rows}
    record = {
        "sensitivity_protocol_sha256": sha(protocol_path),
        "prediction_seal_sha256": sha(seal_path),
        "target_labels_read": False, "target_weights_read": False,
        "rule": "Match frozen GraphGPS predicted-positive count per seed, missingness and mask view.",
        "seeds": targets,
    }
    path = sensitivity / "SENSITIVITY_THRESHOLDS_LOCKED.json"
    fixed_json(path, record)
    print("MISSINGNESS_SENSITIVITY_THRESHOLDS_LOCKED", path)
    return path


def metric_values(y, w, logits, threshold):
    predicted = logits >= threshold
    tp = float(w[(y == 1) & predicted].sum())
    tn = float(w[(y == 0) & ~predicted].sum())
    fp = float(w[(y == 0) & predicted].sum())
    fn = float(w[(y == 1) & ~predicted].sum())
    positive, negative = tp + fn, tn + fp
    require(positive > 0 and negative > 0, "Target requires both weighted classes")
    positive_f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    negative_f1 = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn else 0.0
    denominator = np.sqrt((tp + fp) * positive * negative * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    return {
        "macro_f1": 50 * (positive_f1 + negative_f1),
        "ap": 100 * average_precision_score(y, logits, sample_weight=w),
        "mcc": float(mcc),
        "balanced_accuracy": 50 * (tp / positive + tn / negative),
    }


def rows_for_seed(formal, sensitivity, protocol, seed, ids):
    target_key = protocol["target_key"]
    decision = read(formal / "SOURCE_CONSISTENCY_DECISION.json")
    enabled = decision["decisions"][str(seed)]["structural_residual_enabled"]
    result = []
    # Formal 0.5/0.7 views and their original pre-score threshold lock.
    formal_prediction = formal / f"seed{seed}" / target_key / "PREDICTIONS.npz"
    formal_lock = read(formal / "COUNT_PRESERVING_THRESHOLDS.json")["targets"][target_key][str(seed)]
    with np.load(formal_prediction, allow_pickle=False) as saved:
        require(np.array_equal(saved["ids"].astype(str), ids), "Formal candidate order changed")
        logits, thresholds, cases = saved["logits"], saved["thresholds"], saved["cases"]
    for index, (removal, mask) in enumerate(cases):
        if float(removal) == 0:
            continue
        locked = formal_lock["rows"][index]
        require(float(removal) == locked["removal"] and int(mask) == locked["mask_seed"],
                "Formal threshold case order changed")
        result.append((float(removal), int(mask), logits[index, 0], float(thresholds[index, 0]),
                       logits[index, 1] if enabled else logits[index, 0],
                       float(locked["count_matched_threshold"] if enabled else thresholds[index, 0]),
                       enabled, "formal"))
    # New 0.3/0.8 prediction-only views.
    prediction = sensitivity / f"seed{seed}" / target_key / "SENSITIVITY_PREDICTIONS.npz"
    locked_rows = read(sensitivity / "SENSITIVITY_THRESHOLDS_LOCKED.json")["seeds"][str(seed)]["rows"]
    with np.load(prediction, allow_pickle=False) as saved:
        require(np.array_equal(saved["ids"].astype(str), ids), "Sensitivity candidate order changed")
        logits, thresholds, cases = saved["logits"], saved["thresholds"], saved["cases"]
    for index, (removal, mask) in enumerate(cases):
        locked = locked_rows[index]
        require(float(removal) == locked["removal"] and int(mask) == locked["mask_seed"],
                "Sensitivity threshold case order changed")
        result.append((float(removal), int(mask), logits[index, 0], float(thresholds[index, 0]),
                       logits[index, 1] if enabled else logits[index, 0],
                       float(locked["count_matched_threshold"] if enabled else thresholds[index, 0]),
                       enabled, "posthoc_sensitivity"))
    return result


def score(args, threshold_path):
    formal, sensitivity = args.formal_run.resolve(), args.sensitivity_run.resolve()
    protocol = read(sensitivity / "SENSITIVITY_PROTOCOL.json")
    threshold_lock = read(threshold_path)
    require(threshold_lock["target_labels_read"] is False and
            threshold_lock["target_weights_read"] is False,
            "Sensitivity thresholds accessed target supervision")
    target_path = Path(protocol["target"]["path"])
    with np.load(target_path, allow_pickle=False) as arrays:
        valid = arrays["candidate_year"] == 2015
        ids = arrays["candidate_ids"][valid].astype(str)
        y = arrays["labels"][valid].astype(int)
        w = arrays["weights"][valid].astype(float)
    require(np.isin(y, [0, 1]).all() and np.isfinite(w).all() and (w > 0).all(),
            "Invalid target supervision")
    per_seed = {}
    for seed in protocol["seeds"]:
        cases = rows_for_seed(formal, sensitivity, protocol, seed, ids)
        seed_result = {}
        for removal in (0.3, 0.5, 0.7, 0.8):
            views = [row for row in cases if row[0] == removal]
            require(len(views) == 2, f"Expected two masks: seed {seed}, removal {removal}")
            scores = {arm: [] for arm in ARMS}
            for _, _, anchor_z, anchor_t, hydro_z, hydro_t, _, _ in views:
                scores["GraphGPS_anchor"].append(metric_values(y, w, anchor_z, anchor_t))
                scores["HydroTPC_scale_aware"].append(metric_values(y, w, hydro_z, hydro_t))
            seed_result[str(removal)] = {
                arm: {metric: float(np.mean([view[metric] for view in scores[arm]]))
                      for metric in METRICS} for arm in ARMS
            }
        per_seed[str(seed)] = seed_result
    rng = np.random.default_rng(args.bootstrap_seed)
    summary = {}
    for removal in (0.3, 0.5, 0.7, 0.8):
        key = str(removal)
        summary[key] = {"arms": {}, "paired_delta": {}}
        for arm in ARMS:
            summary[key]["arms"][arm] = {}
            for metric in METRICS:
                values = np.asarray([per_seed[str(seed)][key][arm][metric]
                                     for seed in protocol["seeds"]])
                summary[key]["arms"][arm][metric] = {
                    "mean": float(values.mean()), "sample_std": float(values.std(ddof=1))}
        for metric in METRICS:
            delta = np.asarray([per_seed[str(seed)][key][ARMS[1]][metric] -
                                per_seed[str(seed)][key][ARMS[0]][metric]
                                for seed in protocol["seeds"]])
            draws = delta[rng.integers(0, len(delta), (args.bootstrap, len(delta)))].mean(axis=1)
            summary[key]["paired_delta"][metric] = {
                "mean": float(delta.mean()),
                "bootstrap_95_percent": [float(value) for value in np.quantile(draws, [.025, .975])],
                "positive_seed_count": int((delta > 0).sum()),
                "zero_seed_count": int((delta == 0).sum()),
                "negative_seed_count": int((delta < 0).sum()),
            }
    # The reused formal points must exactly reproduce the archived 0.5/0.7 summary.
    archived = read(formal / "SCALE_AWARE_ROUTING_REPORT.json")["results"][protocol["target_key"]]
    archived_arm = {"GraphGPS_anchor": "global_topology_anchor",
                    "HydroTPC_scale_aware": "HydroTPC_scale_aware"}
    for arm in ARMS:
        for metric in ("macro_f1", "ap"):
            combined = np.mean([summary[str(removal)]["arms"][arm][metric]["mean"]
                                for removal in (0.5, 0.7)])
            expected = archived["missing_summary_percent"][archived_arm[arm]][metric]
            require(abs(combined - expected) < 0.00005,
                    f"Formal identity failed: {arm}/{metric}: {combined} vs {expected}")
    report = {
        "status": "PASS", "target": protocol["target_key"],
        "candidate_count": len(ids), "seeds": protocol["seeds"],
        "mask_seeds": protocol["mask_seeds"], "removals": [0.3, 0.5, 0.7, 0.8],
        "scope": ("Post-hoc missingness sensitivity. The 0.5/0.7 points are the formal locked "
                  "views; 0.3/0.8 are prediction-only frozen-estimator views. Exact thresholds "
                  "were derived from the four frozen 2015 source-validation domains and locked, "
                  "and source-consistency decisions were fixed, before target inference/scoring."),
        "metric_units": {"macro_f1": "percent", "ap": "percent", "mcc": "unit interval",
                         "balanced_accuracy": "percent"},
        "bootstrap": {"unit": "paired training seed", "resamples": args.bootstrap,
                      "random_seed": args.bootstrap_seed},
        "sensitivity_protocol_sha256": sha(sensitivity / "SENSITIVITY_PROTOCOL.json"),
        "prediction_seal_sha256": sha(sensitivity / "SENSITIVITY_PREDICTIONS_LOCKED.json"),
        "threshold_lock_sha256": sha(threshold_path),
        "formal_report_sha256": sha(formal / "SCALE_AWARE_ROUTING_REPORT.json"),
        "summary": summary, "per_seed": per_seed,
    }
    fixed_json(args.report, report)
    rows = []
    for removal in (0.3, 0.5, 0.7, 0.8):
        key = str(removal)
        for arm in ARMS:
            row = {"removal": removal, "arm": arm}
            for metric in METRICS:
                row[metric] = summary[key]["arms"][arm][metric]["mean"]
                row[metric + "_sample_std"] = summary[key]["arms"][arm][metric]["sample_std"]
            rows.append(row)
    fields = list(rows[0])
    from io import StringIO
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    fixed_text(args.csv, buffer.getvalue())
    print("MISSINGNESS_SENSITIVITY_COMPLETE", args.report, args.csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-run", type=Path, required=True)
    parser.add_argument("--sensitivity-run", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=200000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261123)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    require(args.bootstrap >= 1000, "At least 1000 paired-seed bootstrap draws required")
    threshold_path = lock_thresholds(args.sensitivity_run.resolve())
    score(args, threshold_path)


if __name__ == "__main__":
    main()
