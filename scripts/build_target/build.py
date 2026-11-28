#!/usr/bin/env python3
"""Rebuild frozen external candidates; never load or evaluate model weights."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from conversion import ROOT, ORIGINAL, convert, module, sha, write

AUDIT_PATH = ROOT / "FROZEN_STAGE2_AUDIT.json"
TARGET_ID = "4060667920"
BASIN = f"CN_HYBAS_{TARGET_ID}"
SOURCE_HASHES = {
    "stage3.py": "33c7bfde59000087b3af78192474f3d7b9c18b23d49cef1cc3a826b39dba0431",
    "features.py": "97d387876638ca6ba55abf7690f9ed305c66ca3bb8b8e2dc1097d19a9275a744",
    "structure.py": "cc8fb70bc21e9f83906eb72c9468737a39f6ab3bf4f790c556f1cc41bf5df6ed",
}


def audit_preflight(weekly: Path, rivers: Path):
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit["status"] == "SOURCE_AND_GEOMETRY_AUDIT_ONLY"
    assert audit["no_labels_or_model_outputs_read"] is True
    assert sha(weekly) == audit["weekly_sha256"], "Weekly data hash changed; stop before labels"
    for ext, expected in audit["rivers_shape_sha256"].items():
        assert sha(rivers.with_suffix(ext)) == expected, f"HydroRIVERS {ext} changed"
    assert sha(ORIGINAL / "stage2.py") == audit["original_stage2_sha256"]
    for name, expected in SOURCE_HASHES.items():
        path = ROOT / name if name == "structure.py" else ORIGINAL / name
        assert sha(path) == expected, f"Bundled {name} changed"
    selected = [c for c in audit["candidates"] if str(c["HYBAS_ID"]) == TARGET_ID]
    assert len(selected) == 1
    c = selected[0]
    assert c["status"] == "GEOMETRY_PASS_HISTORY_REVIEW_REQUIRED"
    assert not c["source_station_id_overlap"]
    assert not c["historical_uncompressed_graph_matches"]
    assert c["original_stage2_graph"]["connected"] and c["original_stage2_graph"]["acyclic"]
    assert set(c["shared_main_bas_with_source"]) == {"CN_UPPER_YANGTZE"}
    assert all(not v for k, v in c["shared_main_riv_with_source"].items() if k != "CN_UPPER_YANGTZE")
    assert c["shared_main_riv_with_source"]["CN_UPPER_YANGTZE"]
    return audit, c


def verify_stage2(c, basin: str, stage2: Path):
    import pandas as pd

    graph = json.loads((stage2 / "audit/stage2_graph_audit.json").read_text())
    assert graph["status"] == "PASS" and len(graph["basins"]) == 1
    actual = graph["basins"][0]
    expected = c["original_stage2_graph"]
    for key in ("station_count", "matched_station_count", "outlet_hyriv_id",
                "raw_path_segment_count", "contracted_node_count", "contracted_edge_count",
                "match_quality_counts", "connected", "acyclic", "all_station_paths_reach_outlet"):
        assert actual[key] == expected[key], f"Geometry differs: {key}"
    matches = pd.read_csv(stage2 / "audit/station_river_matches.csv")
    expected_matches = {int(x["station_id"]): x for x in c["original_stage2_matches"]}
    assert len(matches) == len(expected_matches)
    for r in matches.itertuples(index=False):
        e = expected_matches[int(r.MonitoringLocationIdentifier)]
        assert int(r.HYRIV_ID) == e["hyriv_id"], "Station-to-reach match changed"
        assert abs(float(r.match_dist_km) - e["distance_km"]) < 1e-5, "Snap distance changed"
        assert r.match_quality == "A"
    nodes = pd.read_csv(stage2 / "graphs" / f"{basin}_nodes.csv")
    edges = pd.read_csv(stage2 / "graphs" / f"{basin}_edges.csv")
    assert len(nodes) == expected["contracted_node_count"]
    assert len(edges) == expected["contracted_edge_count"]
    return actual


def stage3_counts(folder: Path):
    import pandas as pd

    rows = pd.read_csv(folder / "data/candidate_pool_unambiguous.csv")
    rows["anchor_date"] = pd.to_datetime(rows["anchor_date"])
    counts = {}
    for year in range(2012, 2016):
        year_rows = rows[rows.anchor_date.dt.year.eq(year)]
        counts[str(year)] = {
            "positive": int(year_rows.label.eq(1).sum()),
            "negative": int(year_rows.label.eq(0).sum()),
            "canonical_positive": int((year_rows.label.eq(1) & year_rows.is_canonical.eq(1)).sum()),
            "canonical_negative": int((year_rows.label.eq(0) & year_rows.is_canonical.eq(1)).sum()),
            "groups": int(year_rows.overlap_group_id.nunique()),
        }
    return counts


def build(weekly: Path, rivers: Path, out: Path):
    audit, c = audit_preflight(weekly, rivers)
    basin = BASIN
    stations = [int(s) for s in c["station_ids"]]
    destination = out / basin
    if destination.exists():
        raise ValueError(f"Output exists: {destination}; use a new output directory to keep previous evidence")
    destination.mkdir(parents=True)
    pre = {"status": "FROZEN_BEFORE_LABEL_BUILD", "role": "primary", "basin": basin,
           "HYBAS_ID": TARGET_ID, "station_ids": stations,
           "outlet_hyriv_id": int(c["proposed_outlet_hyriv_id"]),
           "weekly_sha256": audit["weekly_sha256"], "rivers_shape_sha256": audit["rivers_shape_sha256"],
           "frozen_stage2_audit_sha256": sha(AUDIT_PATH),
           "stage2_sha256": sha(ORIGINAL / "stage2.py"), "stage3_sha256": sha(ORIGINAL / "stage3.py"),
           "features_sha256": sha(ORIGINAL / "features.py"), "structure_sha256": sha(ROOT / "structure.py"),
           "selection_reason": "Four stations with complete 2012–2015 observations",
           "independence_scope": "Distinct MAIN_BAS from all four HydroTPC training sources; no observed source station ID overlap. PGLEN is a separate study and does not count as a HydroTPC source.",
           "history_status": "REVIEW_REQUIRED: prior HydroTPC target use, model selection and label exposure not exhaustively audited"}
    write(destination / "PRELABEL_FREEZE.json", pre)
    print("FROZEN", destination / "PRELABEL_FREEZE.json", flush=True)

    s2 = module("original_stage2", ORIGINAL / "stage2.py")
    s2.BASINS = {basin: {
        "name_zh": "HydroBASINS 六级子流域 " + TARGET_ID,
        "name_en": "Frozen HydroBASINS level-06 network " + TARGET_ID,
        "station_ids": stations, "topology_type": "HydroRIVERS 连通路径",
        "outlet_hyriv_id": int(c["proposed_outlet_hyriv_id"]), "river_region": "AS"}}
    stage2 = destination / "stage2"
    old_argv = sys.argv
    try:
        sys.argv = ["stage2.py", "--weekly", str(weekly),
                    "--hydrorivers-as", str(rivers), "--hydrorivers-si", str(rivers),
                    "--output", str(stage2)]
        s2.main()
    finally:
        sys.argv = old_argv
    graph = verify_stage2(c, basin, stage2)
    print("GEOMETRY_REPLAY_PASS", graph["contracted_node_count"], flush=True)

    s3 = module("original_stage3", ORIGINAL / "stage3.py")
    stage3 = destination / "stage3"
    try:
        sys.argv = ["stage3.py", "--weekly", str(weekly), "--stage2", str(stage2),
                    "--output", str(stage3)]
        s3.main()
    finally:
        sys.argv = old_argv
    counts = stage3_counts(stage3)
    # Conversion uses the same original source-compatible feature functions.
    write(destination / "TOPOLOGY_SURVEY.json", {
        "basin": basin, "station_ids": stations, "weekly_sha256": sha(weekly),
        "frozen_audit_sha256": sha(AUDIT_PATH), "original_stage2_graph": graph})
    convert(destination, basin, stations)
    npz = destination / f"{basin}.npz"
    with np.load(npz, allow_pickle=False) as a:
        val = a["candidate_year"] == 2015
        assert int(val.sum()) > 0
        observed = {str(label): int((a["labels"][val] == label).sum()) for label in (0, 1)}
        assert a["candidates"].shape[0] == a["labels"].shape[0]
    report = {"status": "DATA_BUILT_HISTORY_REVIEW_REQUIRED", "role": "primary",
              "basin": basin, "HYBAS_ID": TARGET_ID, "stage3_candidate_counts": counts,
              "npz_2015_labels_after_source_split_guard": observed,
              "npz_2015_ap_defined_only_if_both_classes": all(observed[str(i)] > 0 for i in (0, 1)),
              "npz_sha256": sha(npz), "prelabel_freeze_sha256": sha(destination / "PRELABEL_FREEZE.json"),
              "stage2_geometry_replay": "PASS", "no_model_fit_or_scores_run": True,
              "history_status": pre["history_status"], "independence_scope": pre["independence_scope"]}
    write(destination / "FROZEN_BUILD_REPORT.json", report)
    print("DATA_BUILT_HISTORY_REVIEW_REQUIRED", destination / "FROZEN_BUILD_REPORT.json", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weekly", type=Path, required=True)
    ap.add_argument("--rivers", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    build(args.weekly.resolve(), args.rivers.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
