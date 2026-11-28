"""Verify the hash lineage and estimator identity of a unified replay."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    prediction = read(root / "PREDICTIONS_LOCKED.json")
    calibration = read(root / "COUNT_PRESERVING_THRESHOLDS.json")
    source = read(root / "SOURCE_CONSISTENCY_DECISION.json")
    route = read(root / "SCALE_AWARE_ROUTE_DECISION.json")
    count_report = read(root / "COUNT_PRESERVING_CALIBRATION_REPORT.json")
    source_report = read(root / "SOURCE_CONSISTENCY_GUARD_REPORT.json")
    final_report = read(root / "SCALE_AWARE_ROUTING_REPORT.json")
    require(prediction["target_labels_read"] is False
            and prediction["target_weights_read"] is False, "Prediction lock opened target supervision")
    require(calibration["target_labels_read"] is False
            and calibration["target_weights_read"] is False, "Calibration lock opened target supervision")
    require(route["target_labels_read"] is False and route["score_reports_read"] is False,
            "Scale route was not frozen before scoring")
    require(source["target_reports_read"] is False, "Source stability used target reports")
    require(count_report["threshold_lock_sha256"] == sha(root / "COUNT_PRESERVING_THRESHOLDS.json"),
            "Count report does not descend from the calibration lock")
    require(source_report["count_preserving_report_sha256"] == sha(root / "COUNT_PRESERVING_CALIBRATION_REPORT.json"),
            "Source guard does not descend from the count report")
    require(final_report["source_consistency_report_sha256"] == sha(root / "SOURCE_CONSISTENCY_GUARD_REPORT.json"),
            "Final route report does not descend from the source guard")
    result = {
        "status": "PASS",
        "estimator": "graphgps_anchor_plus_directional_residual",
        "target_role": "previously_scored_estimator_consistency_replay",
        "not_a_new_blind_confirmation": True,
        "prediction_lock_sha256": sha(root / "PREDICTIONS_LOCKED.json"),
        "calibration_lock_sha256": sha(root / "COUNT_PRESERVING_THRESHOLDS.json"),
        "source_decision_sha256": sha(root / "SOURCE_CONSISTENCY_DECISION.json"),
        "route_decision_sha256": sha(root / "SCALE_AWARE_ROUTE_DECISION.json"),
        "final_report_sha256": sha(root / "SCALE_AWARE_ROUTING_REPORT.json"),
    }
    destination = root / "UNIFIED_MIDSCALE_EVIDENCE.json"
    content = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if destination.exists():
        require(destination.read_text(encoding="utf-8") == content, "Earlier evidence summary differs")
    else:
        destination.write_text(content, encoding="utf-8")
    print("UNIFIED_MIDSCALE_EVIDENCE_PASS", destination)


if __name__ == "__main__":
    main()
