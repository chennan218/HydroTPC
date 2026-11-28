"""Candidate-scale-aware coordination for the final HydroTPC model."""

from dataclasses import asdict, dataclass

import numpy as np

CANDIDATE_SCALE_THRESHOLD = 200
SOURCE_GAIN_CV_LIMIT = 0.75


@dataclass(frozen=True)
class RouteDecision:
    candidate_count: int
    selected_path: str
    coverage_consistency: bool
    cross_source_stability: bool
    directional_residual_injection: bool
    source_gain_cv: float | None

    def record(self):
        return asdict(self)


def source_gain_cv(source_ap_gains):
    values = np.asarray(source_ap_gains, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("HydroTPC requires four finite positive source-domain AP gains")
    return float(values.std(ddof=0) / values.mean())


def select_route(candidate_count, source_ap_gains=None):
    """Select the HydroTPC path without target labels or target scores."""
    candidate_count = int(candidate_count)
    if candidate_count <= 0:
        raise ValueError("candidate_count must be positive")
    if candidate_count < CANDIDATE_SCALE_THRESHOLD:
        return RouteDecision(candidate_count, "directional_hydrological_encoding_branch",
                             False, False, False, None)
    if source_ap_gains is None:
        raise ValueError("large-cohort inference requires four source-domain AP gains")
    cv = source_gain_cv(source_ap_gains)
    return RouteDecision(candidate_count, "global_topology_interaction_branch",
                         True, True, cv <= SOURCE_GAIN_CV_LIMIT, cv)


def positive_count_threshold(logits, target_count, reference_threshold=0.0):
    """Return an attainable threshold whose positive count is closest to target_count."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 1 or len(logits) == 0 or not np.isfinite(logits).all():
        raise ValueError("logits must be a non-empty finite vector")
    target_count = int(target_count)
    if not 0 <= target_count <= len(logits):
        raise ValueError("target_count is outside the candidate cohort")
    order = np.argsort(-logits, kind="stable")
    values = logits[order]
    group_ends = np.flatnonzero(np.r_[values[1:] != values[:-1], True])
    thresholds = np.r_[np.nextafter(values[0], np.inf), values[group_ends]]
    counts = np.r_[0, group_ends + 1]
    objective = np.stack((np.abs(counts - target_count),
                          np.abs(thresholds - float(reference_threshold))), axis=1)
    chosen = int(np.lexsort((objective[:, 1], objective[:, 0]))[0])
    return float(thresholds[chosen]), int(counts[chosen])


def resolve_prediction(candidate_count, directional_logits, directional_threshold,
                       global_logits, global_threshold, structural_logits,
                       source_ap_gains):
    """Resolve the final score vector and threshold under the frozen policy."""
    directional_logits = np.asarray(directional_logits, dtype=float)
    global_logits = np.asarray(global_logits, dtype=float)
    structural_logits = np.asarray(structural_logits, dtype=float)
    if not (directional_logits.shape == global_logits.shape == structural_logits.shape
            == (int(candidate_count),)):
        raise ValueError("HydroTPC path predictions use different candidate orders")
    decision = select_route(candidate_count, source_ap_gains)
    if decision.selected_path == "directional_hydrological_encoding_branch":
        return directional_logits, float(directional_threshold), decision
    logits = structural_logits if decision.directional_residual_injection else global_logits
    positive_count = int((global_logits >= float(global_threshold)).sum())
    threshold, _ = positive_count_threshold(logits, positive_count, global_threshold)
    return logits, threshold, decision
