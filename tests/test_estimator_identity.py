from hydro_tpc.estimator_identity import (
    GRAPHGPS_ANCHOR,
    SCALEVIEW_HYDRO,
    UNIFIED_LARGE_PATH,
    core_report_contract,
    prediction_estimator,
)


def test_core_runner_does_not_mislabel_calibrated_encoder_as_unified_large_path():
    assert prediction_estimator("hydrotpc") == SCALEVIEW_HYDRO
    assert prediction_estimator("graphgps") == GRAPHGPS_ANCHOR
    contract = core_report_contract(688, True)
    assert contract["continuous_score_estimator"] == SCALEVIEW_HYDRO
    assert contract["unified_large_path_estimator"] == UNIFIED_LARGE_PATH
    assert contract["unified_large_path_executed"] is False
    assert contract["paper_large_path_claim_ready"] is False


def test_small_path_remains_claim_ready():
    contract = core_report_contract(135, False)
    assert contract["evidence_role"] == "directional_path_formal_evaluation"
    assert contract["paper_large_path_claim_ready"] is True
