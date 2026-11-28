#!/usr/bin/env python3
"""Build one preregistered medium-scale target and enforce the 300--3000 gate."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
BUILD_TARGET=HERE.parent/"build_target"
sys.path.insert(0,str(BUILD_TARGET))
from conversion import ORIGINAL, convert, module, sha, write  # noqa:E402


def load_freeze(path: Path, weekly: Path, rivers: Path):
    freeze=json.loads(path.read_text(encoding="utf-8"))
    if freeze.get("status")!="PRELABEL_GEOMETRY_FROZEN": raise ValueError("Wrong freeze status")
    if freeze.get("target_values_read") or freeze.get("target_labels_read") or freeze.get("model_outputs_read"):
        raise ValueError("Prelabel freeze was contaminated")
    if freeze.get("history_review_status")!="PASS": raise ValueError("Prior-use review not confirmed")
    if sha(weekly)!=freeze["weekly_sha256"]: raise ValueError("Weekly input changed after freeze")
    if sha(rivers)!=freeze["rivers_shp_sha256"]: raise ValueError("HydroRIVERS input changed after freeze")
    return freeze


def graph_audit(stage2: Path, basin: str, expected_stations: int):
    report=json.loads((stage2/"audit/stage2_graph_audit.json").read_text(encoding="utf-8"))
    rows=[x for x in report["basins"] if x["basin_id"]==basin]
    if report.get("status")!="PASS" or len(rows)!=1: raise ValueError("Stage2 geometry audit failed")
    row=rows[0]
    for key in ("connected","acyclic","all_station_paths_reach_outlet"):
        if not row.get(key): raise ValueError("Frozen geometry failed: "+key)
    if int(row["matched_station_count"])!=expected_stations: raise ValueError("Not all frozen stations matched")
    return row


def build(freeze_path: Path, weekly: Path, rivers: Path, output: Path):
    freeze=load_freeze(freeze_path,weekly,rivers)
    basin=str(freeze["target"]);stations=list(map(int,freeze["station_ids"]))
    destination=output/basin
    if destination.exists(): raise ValueError(f"Output exists: {destination}")
    destination.mkdir(parents=True)
    shutil.copyfile(freeze_path,destination/"PRELABEL_FREEZE.json")

    stage2_module=module("midscale_original_stage2",ORIGINAL/"stage2.py")
    stage2_module.BASINS={basin:{"name_zh":f"独立中间规模流域 {freeze['HYBAS_ID']}",
        "name_en":f"Independent mid-scale basin {freeze['HYBAS_ID']}","station_ids":stations,
        "topology_type":"frozen HydroBASINS/HydroRIVERS network",
        "outlet_hyriv_id":int(freeze["outlet_hyriv_id"]),"river_region":"AS"}}
    stage2=destination/"stage2";old_argv=sys.argv
    try:
        sys.argv=["stage2.py","--weekly",str(weekly),"--hydrorivers-as",str(rivers),
                  "--hydrorivers-si",str(rivers),"--output",str(stage2)]
        stage2_module.main()
    finally: sys.argv=old_argv
    geometry=graph_audit(stage2,basin,len(stations))
    write(destination/"TOPOLOGY_SURVEY.json",{"basin":basin,"station_ids":stations,
        "weekly_sha256":sha(weekly),"prelabel_freeze_sha256":sha(destination/"PRELABEL_FREEZE.json"),
        "stage2_graph":geometry})

    stage3_module=module("midscale_original_stage3",ORIGINAL/"stage3.py")
    stage3=destination/"stage3"
    try:
        sys.argv=["stage3.py","--weekly",str(weekly),"--stage2",str(stage2),"--output",str(stage3)]
        stage3_module.main()
    finally: sys.argv=old_argv
    convert(destination,basin,stations)
    npz=destination/(basin+".npz")
    with np.load(npz,allow_pickle=False) as data:
        counts={str(y):int((data["candidate_year"]==y).sum()) for y in range(2012,2016)}
        count=counts["2015"]
        # Deliberately do not access labels, weights or target predictions here.
        if data["candidates"].shape[0]!=data["candidate_year"].shape[0]:
            raise ValueError("Candidate arrays disagree")
    lo,hi=map(int,freeze["size_acceptance_range_2015"])
    passed=lo<=count<=hi
    report={"status":"MIDSCALE_SIZE_PASS" if passed else "MIDSCALE_SIZE_OUT_OF_RANGE",
        "target":basin,"candidate_count_by_year":counts,"candidate_count_2015":count,
        "size_range":[lo,hi],"npz_sha256":sha(npz),
        "prelabel_freeze_sha256":sha(destination/"PRELABEL_FREEZE.json"),
        "stage2_geometry":"PASS","target_labels_inspected_for_acceptance":False,
        "target_prevalence_inspected_for_acceptance":False,"model_fit_or_prediction_run":False}
    write(destination/"MIDSCALE_BUILD_REPORT.json",report)
    if not passed:
        print("MIDSCALE_SIZE_OUT_OF_RANGE",basin,count,"retain evidence; freeze next label-free rank",flush=True)
        return
    manifest={"status":"MIDSCALE_SIZE_PASS","protocol":"independent_midscale_external_v1",
        "target":basin,"target_npz_sha256":sha(npz),"candidate_count_2015":count,
        "size_range":[lo,hi],"history_review_status":freeze["history_review_status"],
        "prelabel_freeze_sha256":report["prelabel_freeze_sha256"],
        "build_report_sha256":sha(destination/"MIDSCALE_BUILD_REPORT.json"),
        "target_npz_relative_path":str(Path(basin)/(basin+".npz")),
        "selection_used_target_labels":False,"selection_used_model_outputs":False,
        "pilot_expansion_rule":"pilot2 may expand to formal10 only after integrity review; no model, threshold or route changes"}
    write(destination/"MIDSCALE_TARGET_MANIFEST.json",manifest)
    print("MIDSCALE_SIZE_PASS",basin,count,destination/"MIDSCALE_TARGET_MANIFEST.json",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze",type=Path,required=True)
    ap.add_argument("--weekly",type=Path,required=True)
    ap.add_argument("--rivers",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    build(a.freeze.resolve(),a.weekly.resolve(),a.rivers.resolve(),a.output.resolve())


if __name__=="__main__": main()
