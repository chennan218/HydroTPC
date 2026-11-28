"""Freeze label-free coverage calibration after predictions and before scoring."""
from __future__ import annotations

import numpy as np

from . import common
from .scale_aware import CANDIDATE_SCALE_THRESHOLD, positive_count_threshold
from .estimator_identity import prediction_estimator


REFERENCE_MODEL = "graphgps"
CALIBRATED_MODEL = "hydrotpc"
LOCK_NAME = "COVERAGE_CALIBRATION_LOCK.json"


def _prediction_path(root, model, seed):
    return root / model / ("seed%d" % seed) / "TARGET_PREDICTIONS.npz"


def _load_locked_prediction(root, prediction_lock, model, seed):
    key = model + "/" + str(seed)
    path = _prediction_path(root, model, seed)
    wanted = prediction_lock["prediction_sha256"][key]
    if common.sha(path) != wanted:
        raise ValueError("Prediction changed before coverage calibration: " + key)
    return np.load(path, allow_pickle=False)


def _case_signature(prediction, index):
    return (str(prediction["modes"][index]), float(prediction["removals"][index]),
            int(prediction["mask_seeds"][index]))


def coverage_calibration_lock(root, prediction_lock):
    """Create a deterministic lock without opening target labels or weights."""
    if (prediction_lock.get("target_labels_read") or prediction_lock.get("target_weights_read") or
            not prediction_lock.get("all_predictions_frozen_before_target_scoring")):
        raise ValueError("Coverage calibration requires a complete label-blind prediction lock")
    cfg = common.read(root / "RUN.json")
    candidate_count = int(prediction_lock["candidate_count"])
    models = set(cfg["models"])
    active = (candidate_count >= CANDIDATE_SCALE_THRESHOLD and
              {REFERENCE_MODEL, CALIBRATED_MODEL}.issubset(models))
    records = []
    if active:
        for seed in cfg["seeds"]:
            with _load_locked_prediction(root, prediction_lock, REFERENCE_MODEL, seed) as reference, \
                    _load_locked_prediction(root, prediction_lock, CALIBRATED_MODEL, seed) as calibrated:
                if not np.array_equal(reference["candidate_ids"], calibrated["candidate_ids"]):
                    raise ValueError("Calibration models use different candidate orders: " + str(seed))
                if len(reference["candidate_ids"]) != candidate_count:
                    raise ValueError("Calibration candidate count differs from prediction lock")
                if reference["logits"].shape != calibrated["logits"].shape:
                    raise ValueError("Calibration models use different case dimensions: " + str(seed))
                case_count = int(reference["logits"].shape[0])
                for index in range(case_count):
                    signature = _case_signature(reference, index)
                    if signature != _case_signature(calibrated, index):
                        raise ValueError("Calibration case order differs: " + str(seed))
                    reference_logits = np.asarray(reference["logits"][index], dtype=float)
                    calibrated_logits = np.asarray(calibrated["logits"][index], dtype=float)
                    reference_threshold = float(reference["thresholds"][index])
                    raw_threshold = float(calibrated["thresholds"][index])
                    if (not np.isfinite(reference_logits).all() or
                            not np.isfinite([reference_threshold, raw_threshold]).all()):
                        raise ValueError("Nonfinite value reached coverage calibration")
                    positive_count = int((reference_logits >= reference_threshold).sum())
                    threshold, observed_count = positive_count_threshold(
                        calibrated_logits, positive_count, raw_threshold)
                    records.append(dict(seed=int(seed), case_index=index, mode=signature[0],
                        removal=signature[1], mask_seed=signature[2],
                        reference_positive_count=positive_count,
                        calibrated_positive_count=observed_count,
                        positive_count_absolute_deviation=abs(observed_count-positive_count),
                        raw_source_threshold_logit=raw_threshold,
                        calibrated_threshold_logit=threshold))
    lock = dict(status="PASS" if active else "NOT_REQUIRED",
        protocol="label_free_count_preserving_coverage_v1",
        target=cfg["holdout"], candidate_count=candidate_count,
        candidate_scale_threshold=CANDIDATE_SCALE_THRESHOLD,
        reference_model=REFERENCE_MODEL, calibrated_model=CALIBRATED_MODEL,
        reference_score_estimator=prediction_estimator(REFERENCE_MODEL),
        calibrated_score_estimator=prediction_estimator(CALIBRATED_MODEL),
        changes_continuous_scores=False,
        active=active,
        reason=("candidate count >= boundary and both required models are present" if active else
                "small candidate cohort or required model pair absent"),
        prediction_lock_sha256=common.sha(root / "PREDICTION_LOCK.json"),
        prediction_sha256={key: prediction_lock["prediction_sha256"][key]
            for key in sorted(prediction_lock["prediction_sha256"])
            if key.split("/", 1)[0] in (REFERENCE_MODEL, CALIBRATED_MODEL)},
        rule="minimize same-seed/same-view GraphGPS positive-count deviation; break ties by distance to the HydroTPC source-frozen threshold",
        target_labels_read=False, target_weights_read=False,
        all_predictions_frozen_before_calibration=True,
        calibration_frozen_before_target_scoring=True,
        cases=records)
    destination = root / LOCK_NAME
    if destination.exists() and common.read(destination) != lock:
        raise ValueError("Earlier coverage calibration lock differs")
    common.write(destination, lock)
    print("COVERAGE_CALIBRATION_LOCKED", lock["status"], len(records), "cases", flush=True)
    return lock


def calibrated_threshold(lock, model, seed, case_index, raw_threshold):
    """Return the locked threshold; non-HydroTPC predictions remain untouched."""
    if not lock.get("active") or model != lock["calibrated_model"]:
        return float(raw_threshold), "source_frozen"
    match = [row for row in lock["cases"]
             if row["seed"] == int(seed) and row["case_index"] == int(case_index)]
    if len(match) != 1:
        raise ValueError("Coverage calibration case is missing or duplicated")
    row = match[0]
    if not np.isclose(float(raw_threshold), row["raw_source_threshold_logit"], rtol=0, atol=0):
        raise ValueError("Raw HydroTPC threshold changed after calibration lock")
    return float(row["calibrated_threshold_logit"]), "coverage_calibration_lock"
