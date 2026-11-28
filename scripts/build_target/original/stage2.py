#!/usr/bin/env python3
"""Build frozen Stage-2 graphs for the V30.2 one-time blind external-confirmation basins.

The basin definitions, station IDs and outlet HydroRIVERS IDs are frozen before
test evaluation. Stations are matched to the nearest HydroRIVERS segment whose
downstream chain reaches the frozen outlet. The union of station-to-outlet paths
is contracted into a directed tree while preserving stations, confluences and
the outlet.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx
import geopandas as gpd
from shapely.geometry import Point

BASINS = {
    "CN_POYANG_MIDDLE": {
        "name_zh": "鄱阳湖—长江中游邻近网络",
        "name_en": "Poyang–middle Yangtze network",
        "station_ids": [2, 40, 52, 85, 97, 107, 123, 131],
        "topology_type": "湖泊—中游干流",
        "outlet_hyriv_id": 40665869,
        "river_region": "AS",
    },
    "CN_SONGHUA_CENTRAL": {
        "name_zh": "松花江中部网络",
        "name_en": "Central Songhua River network",
        "station_ids": [19, 27, 67, 68, 96, 106, 118],
        "topology_type": "寒区干支流",
        "outlet_hyriv_id": 40157212,
        "river_region": "AS",
    },
}

ATTR_COLUMNS = [
    "HYRIV_ID", "NEXT_DOWN", "MAIN_RIV", "LENGTH_KM", "DIST_DN_KM",
    "DIST_UP_KM", "CATCH_SKM", "UPLAND_SKM", "ENDORHEIC", "DIS_AV_CMS",
    "ORD_STRA", "ORD_CLAS", "ORD_FLOW", "HYBAS_L12",
]


def read_hydrorivers_attributes(path: Path) -> pd.DataFrame:
    """Read attributes without loading all Asia geometries when possible."""
    try:
        import pyogrio
        frame = pyogrio.read_dataframe(
            path, columns=ATTR_COLUMNS, read_geometry=False
        )
    except Exception:
        frame = gpd.read_file(path, ignore_geometry=True)
        frame = frame[[c for c in ATTR_COLUMNS if c in frame.columns]]
    for col in ("HYRIV_ID", "NEXT_DOWN"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0).astype(np.int64)
    frame = frame.drop_duplicates("HYRIV_ID").reset_index(drop=True)
    return frame


def station_table(weekly: Path, station_ids: Iterable[int]) -> pd.DataFrame:
    usecols = [
        "MonitoringLocationIdentifier", "LongitudeMeasure_WGS84",
        "LatitudeMeasure_WGS84", "MonitoringLocationDescriptionText",
    ]
    raw = pd.read_csv(weekly, usecols=usecols, low_memory=False)
    raw["MonitoringLocationIdentifier"] = pd.to_numeric(
        raw["MonitoringLocationIdentifier"], errors="coerce"
    )
    raw = raw[raw["MonitoringLocationIdentifier"].isin(list(station_ids))].copy()
    raw = raw.dropna(
        subset=["MonitoringLocationIdentifier", "LongitudeMeasure_WGS84",
                "LatitudeMeasure_WGS84"]
    )
    raw["MonitoringLocationIdentifier"] = raw["MonitoringLocationIdentifier"].astype(int)
    first = (
        raw.sort_values("MonitoringLocationIdentifier")
        .drop_duplicates("MonitoringLocationIdentifier")
        .reset_index(drop=True)
    )
    missing = sorted(set(station_ids) - set(first["MonitoringLocationIdentifier"]))
    if missing:
        raise RuntimeError(f"missing station IDs in weekly_land.csv: {missing}")
    return first


def utm_crs(longitude: float, latitude: float) -> str:
    zone = int((longitude + 180.0) // 6.0) + 1
    return f"EPSG:{32600 + zone if latitude >= 0 else 32700 + zone}"


def trace_to_outlet(
    start: int,
    outlet: int,
    next_map: Dict[int, int],
    max_steps: int = 20000,
) -> List[int] | None:
    current = int(start)
    path: List[int] = []
    seen = set()
    for _ in range(max_steps):
        if current in seen or current == 0 or current not in next_map:
            return None
        seen.add(current)
        path.append(current)
        if current == outlet:
            return path
        current = int(next_map.get(current, 0))
    return None


def choose_station_matches(
    stations: pd.DataFrame,
    river_geo: gpd.GeoDataFrame,
    attrs: pd.DataFrame,
    outlet: int,
    max_distance_km: float,
) -> Tuple[pd.DataFrame, Dict[int, List[int]]]:
    center_lon = float(stations["LongitudeMeasure_WGS84"].mean())
    center_lat = float(stations["LatitudeMeasure_WGS84"].mean())
    crs = utm_crs(center_lon, center_lat)

    points = gpd.GeoDataFrame(
        stations.copy(),
        geometry=[
            Point(float(x), float(y))
            for x, y in zip(
                stations["LongitudeMeasure_WGS84"],
                stations["LatitudeMeasure_WGS84"],
            )
        ],
        crs="EPSG:4326",
    ).to_crs(crs)
    rivers = river_geo.to_crs(crs)

    next_map = dict(
        zip(attrs["HYRIV_ID"].astype(int), attrs["NEXT_DOWN"].astype(int))
    )
    used: set[int] = set()
    rows = []
    paths: Dict[int, List[int]] = {}

    for point_row in points.itertuples(index=False):
        sid = int(point_row.MonitoringLocationIdentifier)
        distances = rivers.geometry.distance(point_row.geometry)
        order = np.argsort(distances.to_numpy())[:1000]

        valid = []
        for idx in order:
            hyriv_id = int(rivers.iloc[int(idx)]["HYRIV_ID"])
            distance_km = float(distances.iloc[int(idx)] / 1000.0)
            if distance_km > max_distance_km:
                break
            path = trace_to_outlet(hyriv_id, outlet, next_map)
            if path is not None:
                valid.append((distance_km, hyriv_id, path))
                if len(valid) >= 80:
                    break

        if not valid:
            nearest = [
                (float(distances.iloc[int(i)] / 1000.0),
                 int(rivers.iloc[int(i)]["HYRIV_ID"]))
                for i in order[:10]
            ]
            raise RuntimeError(
                f"{sid}: no HydroRIVERS candidate within {max_distance_km:.1f} km "
                f"reaches outlet {outlet}; nearest={nearest}"
            )

        best_distance = valid[0][0]
        preferred = [
            item for item in valid
            if item[1] not in used and item[0] <= best_distance + 5.0
        ]
        chosen = preferred[0] if preferred else valid[0]
        distance_km, hyriv_id, path = chosen

        if hyriv_id in used:
            raise RuntimeError(
                f"duplicate station-to-segment match {hyriv_id}; "
                "the frozen station-projection graph requires unique station nodes"
            )
        used.add(hyriv_id)
        paths[sid] = path

        quality = (
            "A" if distance_km <= 5.0
            else "B" if distance_km <= 15.0
            else "C" if distance_km <= 30.0
            else "D"
        )
        rows.append({
            "MonitoringLocationIdentifier": sid,
            "HYRIV_ID": hyriv_id,
            "match_dist_km": distance_km,
            "match_quality": quality,
            "path_segment_count": len(path),
            "reaches_frozen_outlet": 1,
        })

    return pd.DataFrame(rows), paths


def build_contracted_graph(
    basin_id: str,
    basin: dict,
    stations: pd.DataFrame,
    matches: pd.DataFrame,
    paths: Dict[int, List[int]],
    attrs: pd.DataFrame,
    local_rivers: gpd.GeoDataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    outlet = int(basin["outlet_hyriv_id"])
    union_nodes = set()
    for path in paths.values():
        union_nodes.update(map(int, path))

    attr = attrs[attrs["HYRIV_ID"].isin(union_nodes)].copy()
    if len(attr) != len(union_nodes):
        missing = sorted(union_nodes - set(attr["HYRIV_ID"].astype(int)))
        raise RuntimeError(f"missing HydroRIVERS attributes: {missing[:20]}")
    attr_idx = attr.set_index("HYRIV_ID", drop=False)

    graph = nx.DiGraph()
    graph.add_nodes_from(union_nodes)
    for hyriv_id in union_nodes:
        nxt = int(attr_idx.loc[hyriv_id, "NEXT_DOWN"])
        if nxt in union_nodes:
            graph.add_edge(hyriv_id, nxt)

    if not nx.is_directed_acyclic_graph(graph):
        raise RuntimeError(f"{basin_id}: raw station-to-outlet union is not a DAG")
    if not nx.is_weakly_connected(graph):
        raise RuntimeError(f"{basin_id}: raw station-to-outlet union is disconnected")
    if outlet not in graph:
        raise RuntimeError(f"{basin_id}: frozen outlet absent from graph")

    station_by_segment: Dict[int, List[int]] = {}
    for row in matches.itertuples(index=False):
        station_by_segment.setdefault(int(row.HYRIV_ID), []).append(
            int(row.MonitoringLocationIdentifier)
        )

    retained = {outlet} | set(station_by_segment)
    for node in graph.nodes:
        if graph.in_degree(node) != 1 or graph.out_degree(node) != 1:
            retained.add(int(node))

    edge_rows = []
    for source in sorted(retained):
        if graph.out_degree(source) == 0:
            continue
        successors = list(graph.successors(source))
        if len(successors) != 1:
            raise RuntimeError(
                f"{basin_id}: HydroRIVERS node {source} has "
                f"{len(successors)} downstream successors"
            )
        current = source
        total_length = 0.0
        count = 0
        while True:
            nxt = int(next(iter(graph.successors(current))))
            length = pd.to_numeric(
                pd.Series([attr_idx.loc[current, "LENGTH_KM"]]),
                errors="coerce",
            ).fillna(0.0).iloc[0]
            total_length += float(length)
            count += 1
            if nxt in retained:
                edge_rows.append({
                    "basin_id": basin_id,
                    "source": f"R{source}",
                    "target": f"R{nxt}",
                    "length_km": total_length,
                    "raw_segment_count": count,
                    "edge_type": "hydrorivers_downstream",
                })
                break
            current = nxt

    contracted = nx.DiGraph()
    contracted.add_nodes_from(retained)
    contracted.add_edges_from([
        (int(str(x["source"])[1:]), int(str(x["target"])[1:]))
        for x in edge_rows
    ])
    if not nx.is_directed_acyclic_graph(contracted):
        raise RuntimeError(f"{basin_id}: contracted graph is not a DAG")
    if not nx.is_weakly_connected(contracted):
        raise RuntimeError(f"{basin_id}: contracted graph is disconnected")

    local_geom = {
        int(row.HYRIV_ID): row.geometry
        for row in local_rivers[local_rivers["HYRIV_ID"].isin(retained)]
        .itertuples(index=False)
    }
    station_meta = stations.set_index("MonitoringLocationIdentifier")

    node_rows = []
    for hyriv_id in sorted(retained):
        raw = attr_idx.loc[hyriv_id]
        sids = sorted(station_by_segment.get(hyriv_id, []))
        is_outlet = hyriv_id == outlet

        if sids:
            node_type = "station_outlet" if is_outlet else "station"
            lon = float(np.mean([
                station_meta.loc[s, "LongitudeMeasure_WGS84"] for s in sids
            ]))
            lat = float(np.mean([
                station_meta.loc[s, "LatitudeMeasure_WGS84"] for s in sids
            ]))
            labels = [
                str(station_meta.loc[s, "MonitoringLocationDescriptionText"])
                for s in sids
            ]
            label = "; ".join(labels)
        elif is_outlet:
            node_type = "outlet"
            geom = local_geom.get(hyriv_id)
            lon = float(geom.centroid.x) if geom is not None else np.nan
            lat = float(geom.centroid.y) if geom is not None else np.nan
            label = "frozen outlet"
        elif graph.in_degree(hyriv_id) > 1:
            node_type = "confluence"
            geom = local_geom.get(hyriv_id)
            lon = float(geom.centroid.x) if geom is not None else np.nan
            lat = float(geom.centroid.y) if geom is not None else np.nan
            label = "confluence"
        else:
            node_type = "other"
            geom = local_geom.get(hyriv_id)
            lon = float(geom.centroid.x) if geom is not None else np.nan
            lat = float(geom.centroid.y) if geom is not None else np.nan
            label = "structural node"

        node_rows.append({
            "basin_id": basin_id,
            "node_id": f"R{hyriv_id}",
            "hyriv_id": hyriv_id,
            "node_type": node_type,
            "station_ids": ";".join(map(str, sids)),
            "in_degree_raw": int(graph.in_degree(hyriv_id)),
            "out_degree_raw": int(graph.out_degree(hyriv_id)),
            "ord_stra": raw.get("ORD_STRA", np.nan),
            "dis_av_cms": raw.get("DIS_AV_CMS", np.nan),
            "upland_skm": raw.get("UPLAND_SKM", np.nan),
            "hybas_l12": raw.get("HYBAS_L12", np.nan),
            "longitude": lon,
            "latitude": lat,
            "label": label,
        })

    report = {
        "basin_id": basin_id,
        "name_zh": basin["name_zh"],
        "station_count": len(stations),
        "matched_station_count": len(matches),
        "outlet_hyriv_id": outlet,
        "raw_path_segment_count": len(union_nodes),
        "contracted_node_count": len(node_rows),
        "contracted_edge_count": len(edge_rows),
        "max_match_distance_km": float(matches["match_dist_km"].max()),
        "match_quality_counts": {
            str(k): int(v)
            for k, v in matches["match_quality"].value_counts().to_dict().items()
        },
        "connected": bool(nx.is_weakly_connected(contracted)),
        "acyclic": bool(nx.is_directed_acyclic_graph(contracted)),
        "all_station_paths_reach_outlet": bool(all(
            trace_to_outlet(
                int(row.HYRIV_ID), outlet,
                dict(zip(attrs["HYRIV_ID"].astype(int),
                         attrs["NEXT_DOWN"].astype(int)))
            ) is not None
            for row in matches.itertuples(index=False)
        )),
    }
    return pd.DataFrame(node_rows), pd.DataFrame(edge_rows), report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", required=True)
    ap.add_argument("--hydrorivers-as", required=True)
    ap.add_argument("--hydrorivers-si", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-match-distance-km", type=float, default=40.0)
    ap.add_argument("--bbox-margin-deg", type=float, default=4.0)
    args = ap.parse_args()

    weekly = Path(args.weekly).resolve()
    river_paths = {
        "AS": Path(args.hydrorivers_as).resolve(),
        "SI": Path(args.hydrorivers_si).resolve(),
    }
    output = Path(args.output).resolve()
    graph_dir = output / "graphs"
    audit_dir = output / "audit"
    graph_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    source_cache = {}

    manifest_rows = []
    all_match_rows = []
    basin_reports = []

    for basin_id, basin in BASINS.items():
        region = str(basin["river_region"])
        river_path = river_paths[region]
        if region not in source_cache:
            attrs = read_hydrorivers_attributes(river_path)
            next_map = dict(
                zip(attrs["HYRIV_ID"].astype(int), attrs["NEXT_DOWN"].astype(int))
            )
            source_cache[region] = (attrs, next_map)
        attrs, next_map = source_cache[region]

        stations = station_table(weekly, basin["station_ids"])
        margin = float(args.bbox_margin_deg)
        bbox = (
            float(stations["LongitudeMeasure_WGS84"].min()) - margin,
            float(stations["LatitudeMeasure_WGS84"].min()) - margin,
            float(stations["LongitudeMeasure_WGS84"].max()) + margin,
            float(stations["LatitudeMeasure_WGS84"].max()) + margin,
        )
        local = gpd.read_file(river_path, bbox=bbox)
        local["HYRIV_ID"] = pd.to_numeric(
            local["HYRIV_ID"], errors="coerce"
        ).fillna(0).astype(np.int64)
        if local.empty:
            raise RuntimeError(f"{basin_id}: no HydroRIVERS segments in bbox {bbox}")

        outlet = int(basin["outlet_hyriv_id"])
        if outlet not in next_map:
            raise RuntimeError(f"{basin_id}: outlet {outlet} absent from HydroRIVERS")

        matches, paths = choose_station_matches(
            stations, local, attrs, outlet, args.max_match_distance_km
        )
        matches.insert(0, "basin_id", basin_id)
        matches = matches.merge(
            stations, on="MonitoringLocationIdentifier", how="left"
        )
        all_match_rows.append(matches)

        nodes, edges, report = build_contracted_graph(
            basin_id, basin, stations, matches, paths, attrs, local
        )
        nodes.to_csv(graph_dir / f"{basin_id}_nodes.csv", index=False)
        edges.to_csv(graph_dir / f"{basin_id}_edges.csv", index=False)
        basin_reports.append(report)

        match_index = matches.set_index("MonitoringLocationIdentifier")
        attr_idx = attrs.set_index("HYRIV_ID")
        for station in stations.itertuples(index=False):
            sid = int(station.MonitoringLocationIdentifier)
            match = match_index.loc[sid]
            river = attr_idx.loc[int(match.HYRIV_ID)]
            manifest_rows.append({
                "basin_id": basin_id,
                "basin_name_zh": basin["name_zh"],
                "basin_role": "one_time_blind_external_confirmation_frozen",
                "MonitoringLocationIdentifier": sid,
                "LongitudeMeasure_WGS84": station.LongitudeMeasure_WGS84,
                "LatitudeMeasure_WGS84": station.LatitudeMeasure_WGS84,
                "MonitoringLocationDescriptionText":
                    station.MonitoringLocationDescriptionText,
                "HYRIV_ID": int(match.HYRIV_ID),
                "NEXT_DOWN": int(river.NEXT_DOWN),
                "MAIN_RIV": int(river.MAIN_RIV),
                "LENGTH_KM": river.LENGTH_KM,
                "DIST_DN_KM": river.DIST_DN_KM,
                "DIST_UP_KM": river.DIST_UP_KM,
                "CATCH_SKM": river.CATCH_SKM,
                "UPLAND_SKM": river.UPLAND_SKM,
                "DIS_AV_CMS": river.DIS_AV_CMS,
                "ORD_STRA": river.ORD_STRA,
                "ORD_CLAS": river.ORD_CLAS,
                "ORD_FLOW": river.ORD_FLOW,
                "HYBAS_L12": river.HYBAS_L12,
                "match_dist_km": match.match_dist_km,
                "match_quality": match.match_quality,
                "review_reason": "",
            })

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(output / "selected_37_station_manifest.csv", index=False)
    pd.concat(all_match_rows, ignore_index=True).to_csv(
        audit_dir / "station_river_matches.csv", index=False
    )

    stage2_manifest = {
        "version": "V30.2-one-time-blind-external-frozen",
        "dataset": "Figshare China water quality Version 4",
        "data_doi": "10.6084/m9.figshare.22584742",
        "paper_doi": "10.5194/essd-16-1137-2024",
        "hydrology": ["HydroRIVERS v1.0 Asia/Siberia", "HydroBASINS v1c"],
        "frozen_period": {
            "train": "2012-2014",
            "validation": "2015-2016",
            "test": "2017-2018",
        },
        "indicators": ["DO", "CODMn", "NH4N", "pH"],
        "selected_basins": {
            basin_id: {
                **basin,
                "nodes_file": f"graphs/{basin_id}_nodes.csv",
                "edges_file": f"graphs/{basin_id}_edges.csv",
            }
            for basin_id, basin in BASINS.items()
        },
        "reserve_basins": {},
        "freeze_rule":
            "No model, threshold or basin-definition changes are permitted "
            "after independent test scores are generated.",
        "important_limitation":
            "Weak labels are not official pollution-event labels.",
    }
    (output / "stage2_manifest.json").write_text(
        json.dumps(stage2_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    audit = {
        "status": "PASS",
        "basins": basin_reports,
        "station_manifest_rows": int(len(manifest)),
        "unique_station_ids": int(
            manifest["MonitoringLocationIdentifier"].nunique()
        ),
    }
    for report in basin_reports:
        if (
            not report["connected"]
            or not report["acyclic"]
            or not report["all_station_paths_reach_outlet"]
            or report["matched_station_count"] != report["station_count"]
            or report["max_match_distance_km"] > args.max_match_distance_km
        ):
            audit["status"] = "FAIL"

    (audit_dir / "stage2_graph_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if audit["status"] != "PASS":
        raise SystemExit(2)
    print("[PASS] V30.2 blind Stage-2 graphs built")


if __name__ == "__main__":
    main()
