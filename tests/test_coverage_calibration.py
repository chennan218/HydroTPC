from pathlib import Path

import numpy as np

from hydro_tpc import common
from hydro_tpc.calibration import calibrated_threshold, coverage_calibration_lock
from hydro_tpc.score import evaluate


def _write_prediction(path: Path, logits, thresholds):
    path.parent.mkdir(parents=True, exist_ok=True)
    n=logits.shape[1]
    np.savez_compressed(path,candidate_ids=np.asarray([f"c{i}" for i in range(n)]),
        logits=logits,thresholds=np.asarray(thresholds,dtype=float),
        modes=np.asarray(["clean","station","station","station","station"]),
        removals=np.asarray([0.,0.5,0.5,0.7,0.7]),
        mask_seeds=np.asarray([0,11,12,11,12]))


def _fixture(tmp_path, candidate_count=200):
    root=tmp_path/"run";root.mkdir()
    common.write(root/"RUN.json",dict(protocol="four_source_external",holdout="TARGET",
        models=["graphgps","hydrotpc"],seeds=[42]))
    grid=np.linspace(-2.,2.,candidate_count)
    reference=np.stack([grid+offset for offset in (0.,0.1,-0.1,0.2,-0.2)])
    hydro=np.stack([1.7*grid+offset for offset in (0.3,0.1,0.2,-0.1,-0.2)])
    reference_path=root/"graphgps/seed42/TARGET_PREDICTIONS.npz"
    hydro_path=root/"hydrotpc/seed42/TARGET_PREDICTIONS.npz"
    _write_prediction(reference_path,reference,[0.0,0.1,-0.1,0.2,-0.2])
    _write_prediction(hydro_path,hydro,[0.4]*5)
    prediction_hashes={"graphgps/42":common.sha(reference_path),
                       "hydrotpc/42":common.sha(hydro_path)}
    lock=dict(protocol="four_source_external",target="TARGET",candidate_count=candidate_count,
        prediction_sha256=prediction_hashes,target_labels_read=False,target_weights_read=False,
        all_predictions_frozen_before_target_scoring=True)
    common.write(root/"PREDICTION_LOCK.json",lock)
    return root,lock,reference_path,hydro_path


def test_large_target_calibration_is_label_free_deterministic_and_count_preserving(tmp_path):
    root,prediction_lock,reference_path,hydro_path=_fixture(tmp_path,200)
    before=(common.sha(reference_path),common.sha(hydro_path))
    first=coverage_calibration_lock(root,prediction_lock)
    second=coverage_calibration_lock(root,prediction_lock)
    assert first==second
    assert first["active"] and first["status"]=="PASS"
    assert first["target_labels_read"] is False
    assert first["target_weights_read"] is False
    assert len(first["cases"])==5
    assert all(row["reference_positive_count"]==row["calibrated_positive_count"]
               for row in first["cases"])
    assert before==(common.sha(reference_path),common.sha(hydro_path))
    with np.load(hydro_path,allow_pickle=False) as prediction:
        threshold,origin=calibrated_threshold(first,"hydrotpc",42,1,prediction["thresholds"][1])
        row=first["cases"][1]
        assert origin=="coverage_calibration_lock"
        assert int((prediction["logits"][1]>=threshold).sum())==row["reference_positive_count"]

    # Labels are created only after the calibration lock. Calibration changes
    # the discrete threshold, never the score vector or its AP.
    labels=(np.arange(200)%3!=0).astype(int)
    target_path=tmp_path/"target.npz"
    np.savez_compressed(target_path,candidate_year=np.full(200,2015),labels=labels,
        weights=np.ones(200),groups=np.arange(200),
        candidate_ids=np.asarray([f"c{i}" for i in range(200)]))
    cfg=common.read(root/"RUN.json")
    def prediction(model,seed):
        return root/model/f"seed{seed}"/"TARGET_PREDICTIONS.npz"
    _,raw_summary,_=evaluate(cfg,target_path,prediction)
    _,calibrated_summary,_=evaluate(cfg,target_path,prediction,calibration_lock=first)
    assert (raw_summary["hydrotpc"]["ap_raw_logit"]==
            calibrated_summary["hydrotpc"]["ap_raw_logit"])


def test_small_target_keeps_source_threshold(tmp_path):
    root,prediction_lock,_,_=_fixture(tmp_path,199)
    lock=coverage_calibration_lock(root,prediction_lock)
    assert lock["active"] is False and lock["cases"]==[]
    threshold,origin=calibrated_threshold(lock,"hydrotpc",42,0,0.4)
    assert threshold==0.4 and origin=="source_frozen"
