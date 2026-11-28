"""Post-score audit of locked predictions; never updates a model or prediction lock.

Two supported formats: --protocol unified (the 688 replay), and --protocol core
(formal main.py runs). The cluster interval conditions on the already selected
model, target, masks and thresholds; it does not estimate basin generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(record):
    return (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def prediction_seal(root, protocol, expected_sha):
    """Verify the original seal, or reconstruct its bytes when an archive omitted it.

    Reconstruction is accepted only when every per-seed lock and prediction remains
    present and one of the historical seal encodings hashes to the downstream locked
    checksum.  Nothing is written into the archived run.
    """
    path = root / "PREDICTIONS_LOCKED.json"
    if path.is_file():
        seal = read(path)
        actual = sha(path)
        require(actual == expected_sha, "Prediction seal differs from downstream lock")
        require(seal.get("target_labels_read") is False and
                seal.get("target_weights_read") is False,
                "Prediction seal accessed target supervision")
        return seal, actual, False, "original_file"

    tasks = {}
    for key, target in protocol["targets"].items():
        for seed in protocol["seeds"]:
            folder = root / f"seed{seed}" / key
            lock_path = folder / "PREDICTION_LOCK.json"
            prediction = folder / "PREDICTIONS.npz"
            require(lock_path.is_file() and prediction.is_file(),
                    f"Archived seal and per-seed prediction are both missing: {key}/{seed}")
            item = read(lock_path)
            require(item.get("target_labels_read") is False and
                    item.get("target_sha256") == target["sha256"] and
                    item.get("prediction_sha256") == sha(prediction),
                    f"Malformed per-seed prediction lock: {key}/{seed}")
            tasks[f"{key}/{seed}"] = sha(lock_path)
    candidates = [
        {"protocol_sha256": sha(root / "PROTOCOL.json"),
         "target_labels_read": False, "target_weights_read": False,
         "all_predictions_frozen_before_target_scoring": True, "tasks": tasks},
        # Early development runs used this compact encoding.  Its supervision
        # isolation is established above from every constituent lock.
        {"protocol_sha256": sha(root / "PROTOCOL.json"), "tasks": tasks},
    ]
    matches = [(record, hashlib.sha256(json_bytes(record)).hexdigest())
               for record in candidates
               if hashlib.sha256(json_bytes(record)).hexdigest() == expected_sha]
    require(len(matches) == 1,
            "Missing prediction seal cannot be reconstructed to the downstream locked checksum")
    return matches[0][0], matches[0][1], True, "hash_exact_reconstruction_in_memory"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_target(path, expected_sha):
    require(sha(path) == expected_sha, f"Target checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as file:
        valid = file["candidate_year"] == 2015
        ids = file["candidate_ids"][valid].astype(str)
        y = file["labels"][valid].astype(int)
        w = file["weights"][valid].astype(float)
        groups = file["groups"][valid].astype(str)
    require(len(y) > 0 and len(set(ids)) == len(ids), "Empty cohort or repeated candidate IDs")
    require(np.isin(y, [0, 1]).all() and np.isfinite(w).all() and (w > 0).all(),
            "Invalid labels or positive group weights")
    require(len(groups) == len(y) and (groups != "").all(), "Missing overlap groups")
    require(all(w[y == label].sum() > 0 for label in (0, 1)), "Target requires both classes")
    return ids, y, w, groups


def confusion(y, pred, w):
    tp = float(w[(y == 1) & pred].sum())
    tn = float(w[(y == 0) & ~pred].sum())
    fp = float(w[(y == 0) & pred].sum())
    fn = float(w[(y == 1) & ~pred].sum())
    return tp, tn, fp, fn


def metrics(y, w, logits, threshold, ap_cache=None):
    pred = logits >= threshold
    tp, tn, fp, fn = confusion(y, pred, w)
    pos, neg = tp + fn, tn + fp
    if pos == 0 or neg == 0:
        return None
    fpos = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.
    fneg = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn else 0.
    denom = np.sqrt((tp + fp) * pos * neg * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.
    if ap_cache is None:
        ap = 100 * average_precision_score(y, logits, sample_weight=w)
    else:
        order, ends = ap_cache
        ordered_weight = w[order]
        true_positive = np.cumsum(ordered_weight * y[order])[ends]
        predicted_positive = np.cumsum(ordered_weight)[ends]
        precision = np.divide(true_positive, predicted_positive,
                              out=np.zeros_like(true_positive), where=predicted_positive != 0)
        ap = 100 * float(np.sum(np.diff(np.r_[0., true_positive]) * precision) / pos)
    return dict(macro_f1=50 * (fpos + fneg),
                ap=ap,
                mcc=float(mcc), balanced_accuracy=50 * (tp / pos + tn / neg))


def unified(args):
    root = args.run
    protocol = read(root / "PROTOCOL.json")
    require(args.target_key in protocol["targets"], "Unknown target key")
    target = protocol["targets"][args.target_key]
    ids, y, w, groups = load_target(args.target or Path(target["path"]), target["sha256"])
    threshold_lock = read(root / "COUNT_PRESERVING_THRESHOLDS.json")
    seal, seal_sha, seal_reconstructed, seal_evidence = prediction_seal(
        root, protocol, threshold_lock["prediction_lock_sha256"])
    require(threshold_lock["prediction_lock_sha256"] == seal_sha
            and threshold_lock["target_labels_read"] is False
            and threshold_lock["target_weights_read"] is False, "Threshold lock lineage failed")
    decisions = read(root / "SOURCE_CONSISTENCY_DECISION.json")
    require(decisions["target_reports_read"] is False, "Source selection accessed target reports")
    route = read(root / "SCALE_AWARE_ROUTE_DECISION.json")
    require(route["target_labels_read"] is False and route["score_reports_read"] is False,
            "Scale route accessed target scores")
    route_path = route["targets"][args.target_key]["selected_path"]
    require(route_path in ("global_topology_structural_path", "hydrological_directional_path"),
            f"Unsupported scale-aware route: {route_path}")
    report = read(root / "SCALE_AWARE_ROUTING_REPORT.json")
    raw_reference = report["results"][args.target_key]["missing_summary_percent"]
    # Keep the paired-delta direction explicit and stable across JSON ordering.
    reference = {name: raw_reference[name] for name in
                 ("global_topology_anchor", "HydroTPC_scale_aware")}
    require(report["route_decision_sha256"] == sha(root / "SCALE_AWARE_ROUTE_DECISION.json"),
            "Report route lineage failed")
    require(report["source_consistency_report_sha256"] ==
            sha(root / "SOURCE_CONSISTENCY_GUARD_REPORT.json"),
            "Report source guard lineage failed")
    guard = read(root / "SOURCE_CONSISTENCY_GUARD_REPORT.json")
    require(guard["count_preserving_report_sha256"] ==
            sha(root / "COUNT_PRESERVING_CALIBRATION_REPORT.json"),
            "Source guard count calibration lineage failed")
    count_report = read(root / "COUNT_PRESERVING_CALIBRATION_REPORT.json")
    require(count_report["threshold_lock_sha256"] ==
            sha(root / "COUNT_PRESERVING_THRESHOLDS.json"),
            "Count report threshold lineage failed")
    rows = []
    for seed in protocol["seeds"]:
        key = f"{args.target_key}/{seed}"
        folder = root / f"seed{seed}" / args.target_key
        path = folder / "PREDICTIONS.npz"
        lock = read(folder / "PREDICTION_LOCK.json")
        require(seal["tasks"][key] == sha(folder / "PREDICTION_LOCK.json") and
                lock["prediction_sha256"] == sha(path) and
                lock["target_sha256"] == target["sha256"], f"Prediction lineage failed: {key}")
        cases_lock = threshold_lock["targets"][args.target_key][str(seed)]
        require(cases_lock["prediction_sha256"] == sha(path), f"Threshold lineage failed: {key}")
        selected = decisions["decisions"][str(seed)]["structural_residual_enabled"]
        with np.load(path, allow_pickle=False) as file:
            require(np.array_equal(file["ids"].astype(str), ids), f"Candidate order changed: {key}")
            logits, thresholds, cases = file["logits"], file["thresholds"], file["cases"]
            require(logits.shape == (5, 3, len(ids)) and thresholds.shape == (5, 4),
                    f"Unexpected array layout: {key}")
            for index, (removal, mask_seed) in enumerate(cases):
                if float(removal) == 0:
                    continue
                locked = cases_lock["rows"][index]
                require(float(removal) == locked["removal"] and
                        int(mask_seed) == locked["mask_seed"], "Case order changed")
                require(np.isfinite(logits[index]).all() and
                        np.isfinite(thresholds[index]).all(), "Nonfinite predictions")
                for name, score, cut in (
                    ("global_topology_anchor", logits[index, 0], thresholds[index, 0]),
                    ("HydroTPC_scale_aware",
                     (logits[index, 2] if route_path == "hydrological_directional_path"
                      else logits[index, 1] if selected else logits[index, 0]),
                     (thresholds[index, 2] if route_path == "hydrological_directional_path"
                      else locked["count_matched_threshold"] if selected else thresholds[index, 0])),
                ):
                    rows.append((int(seed), float(removal), int(mask_seed), name,
                                 np.asarray(score).copy(), float(cut)))
    return ids, y, w, groups, rows, reference, {"protocol": "unified", "target": args.target_key,
        "selected_route": route_path,
        "report_sha256": sha(root / "SCALE_AWARE_ROUTING_REPORT.json"),
        "prediction_lock_sha256": seal_sha,
        "prediction_seal_reconstructed": seal_reconstructed,
        "prediction_seal_evidence": seal_evidence}


def core(args):
    root = args.run
    config = read(root / "RUN.json")
    lock = read(root / "PREDICTION_LOCK.json")
    require(lock["target_labels_read"] is False and lock["target_weights_read"] is False,
            "Prediction lock accessed target supervision")
    target = config["holdout"]
    target_path = args.target or args.project / "data" / f"{target}.npz"
    ids, y, w, groups = load_target(target_path, lock["target_sha256"])
    require(target == lock["target"] and len(ids) == lock["candidate_count"],
            "Target identity changed")
    report = read(root / "REPORT.json")
    require(report["prediction_lock_sha256"] == sha(root / "PREDICTION_LOCK.json"),
            "Report prediction lineage failed")
    calibration_path = root / "COVERAGE_CALIBRATION_LOCK.json"
    if calibration_path.is_file():
        calibration = read(calibration_path)
        require(calibration["prediction_lock_sha256"] == sha(root / "PREDICTION_LOCK.json")
                and calibration["target_labels_read"] is False, "Calibration lineage failed")
        require(report["coverage_calibration_lock_sha256"] == sha(calibration_path),
                "Report calibration lineage failed")
    else:
        # The legacy 135-candidate formal run predates the explicit NOT_REQUIRED
        # calibration lock.  Calibration was outside its N>=200 route, so the
        # absence is accepted only for a sub-200 target and treated as inactive.
        require(len(ids) < 200 and "coverage_calibration_lock_sha256" not in report,
                "Missing calibration lock is allowed only for an uncalibrated legacy sub-200 run")
        calibration = {"active": False, "legacy_absence_reason": "candidate_count_below_200"}
    require(args.method_model in report["summary"],
            f"Method model is absent from REPORT.json: {args.method_model}")
    # Legacy 135-candidate runs used the internal name 'v5'; new runs use
    # 'hydrotpc'.  In both cases the delta is method minus GraphGPS.
    reference = {model: dict(macro_f1=report["summary"][model]["macro_f1"]["station_mean_percent"],
                              ap=report["summary"][model]["ap_raw_logit"]["station_mean_percent"])
                 for model in ("graphgps", args.method_model)}
    rows = []
    for seed in config["seeds"]:
        for model in reference:
            path = root / model / f"seed{seed}" / "TARGET_PREDICTIONS.npz"
            require(sha(path) == lock["prediction_sha256"][f"{model}/{seed}"],
                    f"Prediction checksum mismatch: {model}/{seed}")
            with np.load(path, allow_pickle=False) as file:
                require(np.array_equal(file["candidate_ids"].astype(str), ids),
                        "Candidate order changed")
                for index in range(len(file["modes"])):
                    if str(file["modes"][index]) != "station":
                        continue
                    score = np.asarray(file["logits"][index]).copy()
                    cut = float(file["thresholds"][index])
                    if calibration["active"] and model == calibration["calibrated_model"]:
                        matches = [r for r in calibration["cases"] if r["seed"] == seed
                                   and r["case_index"] == index]
                        require(len(matches) == 1 and
                                matches[0]["raw_source_threshold_logit"] == cut,
                                "Calibrated threshold missing")
                        cut = float(matches[0]["calibrated_threshold_logit"])
                    rows.append((seed, float(file["removals"][index]),
                                 int(file["mask_seeds"][index]), model, score, cut))
    return ids, y, w, groups, rows, reference, {"protocol": "core", "target": target,
        "report_sha256": sha(root / "REPORT.json"),
        "prediction_lock_sha256": sha(root / "PREDICTION_LOCK.json")}


def audit(args):
    ids, y, w, groups, rows, reference, provenance = (unified(args) if args.protocol == "unified"
                                                     else core(args))
    names = list(reference)
    require(len(names) == 2 and rows, "Two locked arms with predictions are required")
    seeds = sorted({row[0] for row in rows})
    cases = sorted({(row[1], row[2]) for row in rows})
    require(len(rows) == len(seeds) * len(cases) * 2, "Incomplete paired seed/view predictions")
    require(len({(seed, removal, mask, arm) for seed, removal, mask, arm, _, _ in rows})
            == len(rows), "Duplicated seed/view predictions")
    point = {}
    for seed in seeds:
        point[str(seed)] = {}
        for name in names:
            values = [metrics(y, w, score, cut) for s, _, _, arm, score, cut in rows
                      if s == seed and arm == name]
            require(len(values) == len(cases), "Missing seed/view")
            point[str(seed)][name] = {metric: float(np.mean([v[metric] for v in values]))
                                      for metric in values[0]}
    mean = {name: {metric: float(np.mean([point[str(s)][name][metric] for s in seeds]))
                   for metric in ("macro_f1", "ap", "mcc", "balanced_accuracy")}
            for name in names}
    for name in names:
        for metric in ("macro_f1", "ap"):
            require(abs(mean[name][metric] - reference[name][metric]) < 0.00005,
                    f"Refuse audit: {name} {metric} differs from locked report "
                    f"({mean[name][metric]:.6f} vs {reference[name][metric]:.6f})")
    # Draw overlap groups once per replicate, shared by all seeds, masks and arms.
    unique, group_index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(args.bootstrap_seed)
    # Score ranks and tie boundaries are invariant under group resampling.
    cached = []
    for seed, removal, mask, arm, z, cut in rows:
        order = np.argsort(-z, kind="stable")
        sorted_scores = z[order]
        ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
        cached.append((seed, removal, mask, arm, z, cut, (order, ends)))
    draw = {name: {metric: [] for metric in mean[name]} for name in names}
    delta = {metric: [] for metric in mean[names[0]]}
    rejected = 0
    for _ in range(args.bootstrap):
        counts = np.bincount(rng.integers(len(unique), size=len(unique)),
                             minlength=len(unique))
        weights = w * counts[group_index]
        if min(weights[y == k].sum() for k in (0, 1)) == 0:
            rejected += 1
            continue
        per_arm = {}
        for name in names:
            scores = [metrics(y, weights, z, cut, ap_cache) for _, _, _, arm, z, cut, ap_cache in cached
                      if arm == name]
            per_arm[name] = {key: float(np.mean([v[key] for v in scores]))
                             for key in draw[name]}
            for metric, value in per_arm[name].items():
                draw[name][metric].append(value)
        for metric in delta:
            delta[metric].append(per_arm[names[1]][metric] - per_arm[names[0]][metric])
    require(args.bootstrap - rejected >= max(50, args.bootstrap // 2),
            "Too many one-class resamples to report a reliable interval")
    interval = lambda x: [float(v) for v in np.quantile(x, [0.025, 0.975])]
    return dict(**provenance, candidate_count=len(ids), overlap_group_count=len(unique),
                seeds=seeds, cases=[dict(removal=r, mask_seed=m) for r, m in cases],
                metric_units=dict(macro_f1="percent", ap="percent", mcc="unit interval",
                                  balanced_accuracy="percent"),
                group_bootstrap=dict(resamples_requested=args.bootstrap,
                    resamples_used=args.bootstrap - rejected, one_class_rejected=rejected,
                    random_seed=args.bootstrap_seed, method="paired percentile, sample overlap groups "
                    "with replacement; preserve candidate weights; fixed predictions and thresholds; "
                    "same group draw for both arms, all seeds and views; recompute metrics"),
                point_estimate=mean,
                per_seed=point,
                confidence_95_percent={name: {metric: interval(draw[name][metric])
                                              for metric in draw[name]} for name in names},
                paired_delta={metric: dict(mean=float(mean[names[1]][metric] - mean[names[0]][metric]),
                                           confidence_95_percent=interval(values))
                              for metric, values in delta.items()},
                delta_order=f"{names[1]} minus {names[0]}",
                interpretation="Post-score conditional overlap-group resampling; not a "
                               "confidence interval over independent pollution events or new basins.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("unified", "core"), required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--target", type=Path, help="Target NPZ (otherwise use frozen protocol path)")
    parser.add_argument("--target-key", default="midscale_external")
    parser.add_argument("--method-model", default="hydrotpc",
                        help="Core-run model key; use v5 for the legacy 135-candidate run")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261123)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.bootstrap >= 100, "At least 100 bootstrap draws required")
    result = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    require(not args.output.exists(), "Output already exists: use a new file for each audit")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print("POSTHOC_TARGET_AUDIT_COMPLETE", args.output)


if __name__ == "__main__":
    main()
