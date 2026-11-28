"""Evaluate label-free GraphGPS prevalence anchoring for the learned residual ranking."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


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
    content = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    path = Path(path)
    if path.exists():
        require(path.read_bytes() == content, f"Locked file differs: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def scores(y, w, z, threshold):
    return {
        "macro_f1": 100 * f1_score(y, z >= threshold, average="macro",
                                    sample_weight=w, zero_division=0),
        "ap": 100 * average_precision_score(y, z, sample_weight=w),
    }


def matched_threshold(logits, target, reference):
    """Choose the attainable score cut with count closest to the anchor."""
    order = np.argsort(-logits, kind="stable")
    z = logits[order]
    group_ends = np.flatnonzero(np.r_[z[1:] != z[:-1], True])
    thresholds = np.r_[np.nextafter(z[0], np.inf), z[group_ends]]
    values = np.r_[0.0, group_ends + 1.0]
    # The reference threshold is only a deterministic tie-breaker; target labels
    # are unavailable at this stage.
    objective = np.stack((np.abs(values - target), np.abs(thresholds - reference)), axis=1)
    chosen = int(np.lexsort((objective[:, 1], objective[:, 0]))[0])
    return float(thresholds[chosen]), float(values[chosen])


def prepare_thresholds(out, protocol):
    """Lock every adaptive threshold before opening any target label array."""
    record = {
        "protocol_sha256": sha(out / "PROTOCOL.json"),
        "prediction_lock_sha256": sha(out / "PREDICTIONS_LOCKED.json"),
        "target_labels_read": False,
        "target_weights_read": False,
        "rule": "Match the frozen GraphGPS predicted-positive count per seed and view.",
        "targets": {},
    }
    for key, spec in protocol["targets"].items():
        target_path = Path(spec["path"])
        require(sha(target_path) == spec["sha256"], f"Target changed: {key}")
        with np.load(target_path, allow_pickle=False) as arrays:
            valid = arrays["candidate_year"] == 2015
            ids = arrays["candidate_ids"][valid].astype(str)
        target_record = {}
        for seed in protocol["seeds"]:
            prediction = out / f"seed{seed}" / key / "PREDICTIONS.npz"
            prediction_lock = out / f"seed{seed}" / key / "PREDICTION_LOCK.json"
            require(read(prediction_lock)["prediction_sha256"] == sha(prediction),
                    f"Prediction lock differs: {key}/{seed}")
            with np.load(prediction, allow_pickle=False) as saved:
                require(np.array_equal(ids, saved["ids"]), "Candidate order changed")
                logits = saved["logits"]
                thresholds = saved["thresholds"]
                cases = saved["cases"]
            rows = []
            for index, (removal, mask) in enumerate(cases):
                anchor, residual = logits[index, 0], logits[index, 1]
                anchor_threshold = float(thresholds[index, 0])
                residual_reference = float(thresholds[index, 1])
                predicted = anchor >= anchor_threshold
                anchor_count = int(predicted.sum())
                count_threshold, count_achieved = matched_threshold(
                    residual, anchor_count, residual_reference)
                rows.append({
                    "removal": float(removal), "mask_seed": int(mask),
                    "anchor_threshold": anchor_threshold,
                    "residual_fixed_threshold": residual_reference,
                    "anchor_positive_count": anchor_count,
                    "count_matched_threshold": count_threshold,
                    "count_matched_achieved": int(round(count_achieved)),
                })
            target_record[str(seed)] = {
                "prediction_sha256": sha(prediction), "rows": rows,
            }
        record["targets"][key] = target_record
    lock(out / "COUNT_PRESERVING_THRESHOLDS.json", record)
    return record


def evaluate(out, protocol, calibration):
    results = {}
    for key, spec in protocol["targets"].items():
        target_path = Path(spec["path"])
        with np.load(target_path, allow_pickle=False) as arrays:
            valid = arrays["candidate_year"] == 2015
            ids = arrays["candidate_ids"][valid].astype(str)
            y = arrays["labels"][valid].astype(int)
            w = arrays["weights"][valid].astype(float)
        require(np.isin(y, [0, 1]).all(), "Invalid target labels")
        by_seed = {}
        for seed in protocol["seeds"]:
            prediction = out / f"seed{seed}" / key / "PREDICTIONS.npz"
            with np.load(prediction, allow_pickle=False) as saved:
                require(np.array_equal(ids, saved["ids"]), "Candidate order changed before scoring")
                logits = saved["logits"]
                thresholds = saved["thresholds"]
                cases = saved["cases"]
            locked = calibration["targets"][key][str(seed)]["rows"]
            rows = []
            for index, (removal, mask) in enumerate(cases):
                require(float(removal) == locked[index]["removal"]
                        and int(mask) == locked[index]["mask_seed"], "Locked case order changed")
                rows.append({
                    "removal": float(removal), "mask_seed": int(mask),
                    "scores": {
                        "GraphGPS_anchor": scores(y, w, logits[index, 0], thresholds[index, 0]),
                        "residual_fixed_threshold": scores(y, w, logits[index, 1], thresholds[index, 1]),
                        "residual_count_preserving": scores(
                            y, w, logits[index, 1], locked[index]["count_matched_threshold"]),
                    },
                })
            by_seed[str(seed)] = rows
        arms = list(next(iter(by_seed.values()))[0]["scores"])
        per_seed = {
            seed: {
                arm: {
                    metric: float(np.mean([row["scores"][arm][metric]
                                           for row in rows if row["removal"] != 0]))
                    for metric in ("macro_f1", "ap")
                } for arm in arms
            } for seed, rows in by_seed.items()
        }
        means = {
            arm: {
                metric: float(np.mean([row[arm][metric] for row in per_seed.values()]))
                for metric in ("macro_f1", "ap")
            } for arm in arms
        }
        anchor = means["GraphGPS_anchor"]
        deltas = {
            arm: {metric: means[arm][metric] - anchor[metric]
                  for metric in ("macro_f1", "ap")}
            for arm in arms if arm != "GraphGPS_anchor"
        }
        results[key] = {
            "target": spec["target"], "missing_summary_percent": means,
            "delta_vs_graphgps_anchor_pp": deltas,
            "missing_per_seed_percent": per_seed, "per_seed_and_layout": by_seed,
        }
        print("COUNT_CALIBRATION_SCORED", key, means, flush=True)
    report = {
        "method": "Label-free GraphGPS positive-count anchoring of HydroTPC residual rankings",
        "scope": "All thresholds were derived and locked before target labels or target weights were read.",
        "seeds": protocol["seeds"],
        "threshold_lock_sha256": sha(out / "COUNT_PRESERVING_THRESHOLDS.json"),
        "results": results,
    }
    lock(out / "COUNT_PRESERVING_CALIBRATION_REPORT.json", report)
    print("COUNT_PRESERVING_CALIBRATION_COMPLETE", len(results),
          out / "COUNT_PRESERVING_CALIBRATION_REPORT.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path,
                        default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = (args.out or args.project / "outputs/graphgps_representation_residual_pilot").resolve()
    protocol = read(out / "PROTOCOL.json")
    require((out / "PREDICTIONS_LOCKED.json").is_file(),
            "Label-free representation-residual predictions are not locked")
    calibration = prepare_thresholds(out, protocol)
    evaluate(out, protocol, calibration)


if __name__ == "__main__":
    main()
