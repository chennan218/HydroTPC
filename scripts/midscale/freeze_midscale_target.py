#!/usr/bin/env python3
"""Freeze an independent medium-scale basin without reading water-quality values.

The ranking uses only station identity, coordinates, dates, indicator names and
HydroBASINS/HydroRIVERS geometry.  The ``Value`` column is deliberately not
requested.  Model files, labels and prediction files are never opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

INDICATORS = {"DO", "CODMn", "NH4N", "pH"}
# Four source catchments plus the previously opened upper-Yangtze external
# catchment.  Excluding the whole MAIN_BAS is stricter than excluding only the
# two known level-06 polygons inside it.
SOURCE_MAIN_BAS = {"4060012990", "4060010150", "4060007850", "4060009170", "4060009880"}
SOURCE_STATIONS = {
    "3", "51", "72", "104", "110", "117", "136", "13", "55", "56", "58", "80", "102", "125",
    "6", "38", "43", "46", "57", "59", "74", "84", "87", "89", "99", "100",
    "25", "45", "90", "92", "130", "132",
}
KNOWN_HYDROTPC_TARGETS = {"4060006520", "4060667920", "4060883040"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_exclusions(path: Path | None) -> tuple[set[str], set[str], str | None]:
    basins, stations = set(KNOWN_HYDROTPC_TARGETS), set(SOURCE_STATIONS)
    digest = None
    if path:
        raw = json.loads(path.read_text(encoding="utf-8"))
        basins.update(map(str, raw.get("hydrobasins_ids", [])))
        stations.update(map(str, raw.get("station_ids", [])))
        digest = sha(path)
    return basins, stations, digest


def station_metadata(weekly: Path, min_weeks: int) -> pd.DataFrame:
    # Intentionally omit Value and every derived label column.
    cols = ["MonitoringLocationIdentifier", "LongitudeMeasure_WGS84",
            "LatitudeMeasure_WGS84", "MonitoringDate", "IndicatorsName"]
    raw = pd.read_csv(weekly, usecols=cols, dtype={"MonitoringLocationIdentifier": str}, low_memory=False)
    raw = raw[raw["IndicatorsName"].isin(INDICATORS)].copy()
    raw["date"] = pd.to_datetime(raw["MonitoringDate"], dayfirst=True, errors="coerce")
    raw = raw[raw["date"].dt.year.between(2012, 2015)].dropna(
        subset=["date", "LongitudeMeasure_WGS84", "LatitudeMeasure_WGS84"])
    complete = (raw.groupby(["MonitoringLocationIdentifier", "date"])["IndicatorsName"]
                  .nunique().eq(len(INDICATORS)).rename("complete4").reset_index())
    complete = complete[complete.complete4]
    complete["year"] = complete.date.dt.year
    counts = complete.groupby(["MonitoringLocationIdentifier", "year"]).size().unstack(fill_value=0)
    for year in range(2012, 2016):
        if year not in counts: counts[year] = 0
    eligible = counts[(counts[[2012, 2013, 2014, 2015]] >= min_weeks).all(axis=1)].copy()
    coords = (raw.sort_values(["MonitoringLocationIdentifier", "date"])
                .drop_duplicates("MonitoringLocationIdentifier")
                .set_index("MonitoringLocationIdentifier")[["LongitudeMeasure_WGS84", "LatitudeMeasure_WGS84"]])
    result = eligible.join(coords, how="inner").reset_index()
    result["complete4_weeks_2012_2015"] = result[[2012, 2013, 2014, 2015]].sum(axis=1)
    return result


def load_basins(path: Path):
    import geopandas as gpd
    basins = gpd.read_file(path)
    required = {"HYBAS_ID", "MAIN_BAS"}
    if not required.issubset(basins.columns):
        raise ValueError(f"HydroBASINS file lacks {sorted(required - set(basins.columns))}")
    basins = basins.to_crs("EPSG:4326")
    basins["HYBAS_ID"] = basins["HYBAS_ID"].astype("int64").astype(str)
    basins["MAIN_BAS"] = basins["MAIN_BAS"].astype("int64").astype(str)
    return basins


def rank_basins(stations: pd.DataFrame, basins, excluded_basins: set[str],
                excluded_stations: set[str], min_stations: int, max_stations: int,
                group_field: str = "HYBAS_ID"):
    import geopandas as gpd
    stations = stations[~stations.MonitoringLocationIdentifier.astype(str).isin(excluded_stations)].copy()
    points = gpd.GeoDataFrame(stations, geometry=gpd.points_from_xy(
        stations.LongitudeMeasure_WGS84, stations.LatitudeMeasure_WGS84), crs="EPSG:4326")
    joined_all = gpd.sjoin(points, basins[["HYBAS_ID", "MAIN_BAS", "geometry"]], predicate="within", how="inner")
    if group_field not in ("HYBAS_ID", "MAIN_BAS"):
        raise ValueError("group_field must be HYBAS_ID or MAIN_BAS")
    rows=[];audit_rows=[]
    group_keys=["HYBAS_ID","MAIN_BAS"] if group_field=="HYBAS_ID" else ["MAIN_BAS"]
    for key, group in joined_all.groupby(group_keys):
        if group_field=="HYBAS_ID":
            hybas,main=key
        else:
            main=str(key[0] if isinstance(key,tuple) else key);hybas=main
        hybas=str(hybas);main=str(main);n=int(len(group))
        base=dict(GROUP_FIELD=group_field,HYBAS_ID=hybas,MAIN_BAS=main,
                  eligible_station_count=n)
        if hybas in excluded_basins:
            audit_rows.append(dict(base,accepted=False,rejection_reason="prior_target_exclusion"));continue
        if main in SOURCE_MAIN_BAS:
            audit_rows.append(dict(base,accepted=False,rejection_reason="source_main_basin_exclusion"));continue
        group = group.sort_values(["complete4_weeks_2012_2015", "MonitoringLocationIdentifier"],
                                  ascending=[False, True])
        if n < min_stations:
            audit_rows.append(dict(base,accepted=False,rejection_reason="below_minimum_station_gate"));continue
        selected = group.iloc[:max_stations].copy()
        nsel = len(selected)
        if nsel < min_stations:
            audit_rows.append(dict(base,accepted=False,rejection_reason="below_minimum_after_cap"));continue
        # Label-free workload proxy: possible 2--4 station combinations times
        # the weakest station's complete-week support.  It is used only for ranking.
        combinations = sum(math.comb(nsel, k) for k in range(2, min(4, nsel) + 1))
        support = int(selected[[2012, 2013, 2014, 2015]].min(axis=1).median())
        proxy = combinations * support
        rows.append(dict(GROUP_FIELD=group_field,HYBAS_ID=str(hybas), MAIN_BAS=str(main), eligible_station_count=n,
            frozen_station_count=nsel, station_ids=";".join(selected.MonitoringLocationIdentifier.astype(str)),
            min_complete4_weeks_per_station_year=int(selected[[2012, 2013, 2014, 2015]].min().min()),
            label_free_workload_proxy=proxy,
            rank_distance=abs(math.log(max(proxy,1))-math.log(1200))))
        audit_rows.append(dict(base,accepted=True,rejection_reason="",
            frozen_station_count=nsel,label_free_workload_proxy=proxy))
    ranked_columns=["GROUP_FIELD","HYBAS_ID","MAIN_BAS","eligible_station_count",
        "frozen_station_count","station_ids","min_complete4_weeks_per_station_year",
        "label_free_workload_proxy","rank_distance"]
    ranked = pd.DataFrame(rows,columns=ranked_columns)
    if not ranked.empty:
        ranked=ranked.sort_values(["rank_distance", "HYBAS_ID"]).reset_index(drop=True)
    audit=pd.DataFrame(audit_rows).sort_values(
        ["accepted","eligible_station_count","HYBAS_ID"],ascending=[False,False,True]).reset_index(drop=True)
    joined = joined_all[~joined_all.HYBAS_ID.isin(excluded_basins) &
                        ~joined_all.MAIN_BAS.isin(SOURCE_MAIN_BAS)]
    return ranked, joined, audit


def select_outlet(rivers_path: Path, polygon):
    import geopandas as gpd
    cols=["HYRIV_ID","NEXT_DOWN","UPLAND_SKM","DIS_AV_CMS","MAIN_RIV","geometry"]
    rivers=gpd.read_file(rivers_path, bbox=polygon.bounds)
    missing=set(cols)-set(rivers.columns)
    if missing: raise ValueError(f"HydroRIVERS file lacks {sorted(missing)}")
    rivers=rivers[cols].to_crs("EPSG:4326")
    local=rivers[rivers.intersects(polygon)].copy()
    local["HYRIV_ID"]=pd.to_numeric(local.HYRIV_ID).astype("int64")
    local["NEXT_DOWN"]=pd.to_numeric(local.NEXT_DOWN).fillna(0).astype("int64")
    inside=set(local.HYRIV_ID.astype(int))
    exits=local[~local.NEXT_DOWN.astype(int).isin(inside)].copy()
    if exits.empty: raise RuntimeError("No HydroRIVERS outlet leaves the frozen HydroBASINS polygon")
    for col in ("UPLAND_SKM","DIS_AV_CMS"):
        exits[col]=pd.to_numeric(exits[col], errors="coerce").fillna(-1)
    exits=exits.sort_values(["UPLAND_SKM","DIS_AV_CMS","HYRIV_ID"], ascending=[False,False,True])
    row=exits.iloc[0]
    return int(row.HYRIV_ID), int(row.MAIN_RIV), int(len(local)), int(len(exits))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weekly", type=Path, required=True)
    ap.add_argument("--hydrobasins", type=Path, required=True)
    ap.add_argument("--rivers", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--exclusions", type=Path)
    ap.add_argument("--rank-index", type=int, default=0)
    ap.add_argument("--min-stations", type=int, default=6)
    ap.add_argument("--max-stations", type=int, default=10)
    ap.add_argument("--min-weeks-per-year", type=int, default=26)
    ap.add_argument("--group-field", choices=("HYBAS_ID","MAIN_BAS"), default="HYBAS_ID",
                    help="Use MAIN_BAS when level-06 polygons are too small for a station network")
    ap.add_argument("--confirm-no-prior-hydrotpc-use", action="store_true")
    a=ap.parse_args()
    if not a.confirm_no_prior_hydrotpc_use:
        raise SystemExit("Stop: author must confirm the exclusion list covers all prior HydroTPC targets")
    for path in (a.weekly,a.hydrobasins,a.rivers):
        if not path.is_file(): raise FileNotFoundError(path)
    excluded_basins,excluded_stations,exclusion_sha=read_exclusions(a.exclusions)
    stations=station_metadata(a.weekly,a.min_weeks_per_year)
    basins=load_basins(a.hydrobasins)
    ranked,joined,screening=rank_basins(stations,basins,excluded_basins,excluded_stations,
                                        a.min_stations,a.max_stations,a.group_field)
    a.output.mkdir(parents=True,exist_ok=False)
    ranked.to_csv(a.output/"LABEL_FREE_TARGET_RANKING.csv",index=False)
    screening.to_csv(a.output/"LABEL_FREE_TARGET_SCREENING.csv",index=False)
    if ranked.empty:
        raise RuntimeError("No independent basin passed the label-free station/coverage gate; "
                           "the complete rejection audit was retained")
    if not 0<=a.rank_index<len(ranked): raise IndexError("rank-index outside label-free ranking")
    chosen=ranked.iloc[a.rank_index]
    if a.group_field=="HYBAS_ID":
        geometry=basins[basins.HYBAS_ID.eq(str(chosen.HYBAS_ID))].geometry.iloc[0]
    else:
        geometry=basins[basins.MAIN_BAS.eq(str(chosen.MAIN_BAS))].geometry.unary_union
    outlet,main_riv,river_count,outlet_count=select_outlet(a.rivers,geometry)
    station_ids=str(chosen.station_ids).split(";")
    freeze=dict(status="PRELABEL_GEOMETRY_FROZEN",protocol="independent_midscale_external_v1",
        target=f"CN_HYBAS_{chosen.HYBAS_ID}",HYBAS_ID=str(chosen.HYBAS_ID),MAIN_BAS=str(chosen.MAIN_BAS),
        spatial_group_field=a.group_field,
        station_ids=station_ids,outlet_hyriv_id=outlet,main_riv=main_riv,
        label_free_ranking_index=int(a.rank_index),label_free_workload_proxy=int(chosen.label_free_workload_proxy),
        eligible_station_count=int(chosen.eligible_station_count),frozen_station_count=len(station_ids),
        local_river_segment_count=river_count,outlet_candidate_count=outlet_count,
        size_acceptance_range_2015=[300,3000],
        weekly_sha256=sha(a.weekly),hydrobasins_sha256=sha(a.hydrobasins),rivers_shp_sha256=sha(a.rivers),
        exclusions_sha256=exclusion_sha,history_review_status="PASS",
        label_free_screening_sha256=sha(a.output/"LABEL_FREE_TARGET_SCREENING.csv"),
        screening_group_count=int(len(screening)),screening_accepted_count=int(screening.accepted.sum()),
        author_confirmation="Exclusion list covers every basin/target previously opened during HydroTPC development",
        prohibited_selection_fields=["Value","weak label","positive prevalence","model score","prediction"],
        fields_read=["station ID","coordinates","date","indicator name","HydroBASINS geometry","HydroRIVERS geometry/attributes"],
        target_values_read=False,target_labels_read=False,model_outputs_read=False)
    write(a.output/"PRELABEL_FREEZE.json",freeze)
    print("MIDSCALE_PRELABEL_FREEZE",freeze["target"],len(station_ids),outlet,a.output/"PRELABEL_FREEZE.json",flush=True)


if __name__=="__main__":
    main()
