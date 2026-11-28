"""Machine-readable estimator identities for evidence and manuscript audits."""

SCALEVIEW_HYDRO = "scaleview_hydro_encoder"
GRAPHGPS_ANCHOR = "graphgps_global_topology_anchor"
UNIFIED_LARGE_PATH = "graphgps_anchor_plus_directional_residual"


def prediction_estimator(model):
    if model == "hydrotpc":
        return SCALEVIEW_HYDRO
    if model == "graphgps":
        return GRAPHGPS_ANCHOR
    return model


def core_report_contract(candidate_count, calibration_active):
    """Describe exactly what the core formal runner evaluated.

    The core runner can calibrate ScaleViewHydro against GraphGPS counts.  It
    does not train or inject the representation residual used by the unified
    large-candidate path; that path has a separate locked replay entry point.
    """
    large = int(candidate_count) >= 200
    return {
        "continuous_score_estimator": SCALEVIEW_HYDRO,
        "threshold_rule": ("graphgps_positive_count_calibration" if calibration_active
                           else "source_frozen_threshold"),
        "unified_large_path_estimator": UNIFIED_LARGE_PATH,
        "unified_large_path_executed": False,
        "evidence_role": ("historical_encoder_calibration_audit" if large
                          else "directional_path_formal_evaluation"),
        "paper_large_path_claim_ready": not large,
    }
