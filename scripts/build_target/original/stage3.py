#!/usr/bin/env python3
"""Build frozen weak-supervision labels and connected candidate subgraphs.

The script fits all robust baselines on 2012–2014 only. It does not use
validation/test values to choose thresholds or normalization parameters.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, math, os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import networkx as nx

INDICATORS = ["DO", "CODMn", "NH4N", "pH"]


def split_name(d: pd.Timestamp) -> str | None:
    y = d.year
    if 2012 <= y <= 2014: return "train"
    if 2015 <= y <= 2016: return "validation"
    if 2017 <= y <= 2018: return "test"
    return None


def season_id(week: int) -> int:
    return min(4, (int(week) - 1) // 13 + 1)


def robust_stats(values: pd.Series) -> Tuple[float, float, int]:
    s = pd.to_numeric(values, errors="coerce").dropna()
    med = float(s.median())
    mad = float((s - med).abs().median())
    return med, mad, int(len(s))


def severity(ind: str, x: float) -> int:
    if pd.isna(x): return -1
    if ind == "DO":
        if x >= 5: return 0
        if x >= 3: return 1
        if x >= 2: return 2
        return 3
    if ind == "CODMn":
        if x <= 6: return 0
        if x <= 10: return 1
        if x <= 15: return 2
        return 3
    if ind == "NH4N":
        if x <= 1: return 0
        if x <= 1.5: return 1
        if x <= 2: return 2
        return 3
    if ind == "pH":
        return 0 if 6 <= x <= 9 else 3
    raise KeyError(ind)


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    aa, bb = set(a), set(b)
    return len(aa & bb) / max(1, len(aa | bb))


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n)); self.r = [0] * n
    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b: return
        if self.r[a] < self.r[b]: a, b = b, a
        self.p[b] = a
        if self.r[a] == self.r[b]: self.r[a] += 1


def build_projection(nodes: pd.DataFrame, edges: pd.DataFrame):
    dg = nx.DiGraph()
    for r in nodes.itertuples(index=False): dg.add_node(r.node_id)
    for r in edges.itertuples(index=False): dg.add_edge(r.source, r.target)
    ug = dg.to_undirected()
    station_node_to_id = {}
    for r in nodes.itertuples(index=False):
        if str(r.node_type).startswith("station") and pd.notna(r.station_ids):
            station_node_to_id[str(r.node_id)] = str(r.station_ids).split(";")[0]
    sg = nx.Graph(); sg.add_nodes_from(station_node_to_id.values())
    sdg = nx.DiGraph(); sdg.add_nodes_from(station_node_to_id.values())
    node_by_station = {v: k for k, v in station_node_to_id.items()}
    for a, b in itertools.combinations(station_node_to_id, 2):
        p = nx.shortest_path(ug, a, b)
        if all(x not in station_node_to_id for x in p[1:-1]):
            sa, sb = station_node_to_id[a], station_node_to_id[b]
            sg.add_edge(sa, sb)
            if nx.has_path(dg, a, b): sdg.add_edge(sa, sb)
            if nx.has_path(dg, b, a): sdg.add_edge(sb, sa)
    return dg, ug, sg, sdg, node_by_station


def enumerate_templates(basin_id: str, nodes: pd.DataFrame, edges: pd.DataFrame):
    dg, ug, sg, sdg, node_by_station = build_projection(nodes, edges)
    station_ids = sorted(sg.nodes(), key=lambda x: int(x))
    templates, tnodes, tedges = [], [], []
    edge_lookup = {(str(r.source), str(r.target)): r for r in edges.itertuples(index=False)}
    tidx = 0
    for k in range(2, min(5, len(station_ids)) + 1):
        for comb in itertools.combinations(station_ids, k):
            sub = sg.subgraph(comb)
            if not nx.is_connected(sub): continue
            tidx += 1
            tid = f"{basin_id}_T{tidx:04d}"
            contracted_nodes = set()
            for a, b in itertools.combinations(comb, 2):
                p = nx.shortest_path(ug, node_by_station[a], node_by_station[b])
                contracted_nodes.update(p)
            induced_edges = []
            for u, v in dg.edges():
                if u in contracted_nodes and v in contracted_nodes:
                    induced_edges.append((u, v))
            templates.append({
                "template_id": tid, "basin_id": basin_id, "station_count": len(comb),
                "station_ids": ";".join(comb), "projection_edge_count": sub.number_of_edges(),
                "projection_diameter": nx.diameter(sub), "graph_node_count": len(contracted_nodes),
                "graph_edge_count": len(induced_edges)
            })
            for nid in sorted(contracted_nodes):
                rr = nodes.loc[nodes.node_id.astype(str) == str(nid)].iloc[0].to_dict()
                rr.update({"template_id": tid})
                tnodes.append(rr)
            for u, v in induced_edges:
                rr = edge_lookup[(str(u), str(v))]._asdict()
                rr.update({"template_id": tid})
                tedges.append(rr)
    return pd.DataFrame(templates), pd.DataFrame(tnodes), pd.DataFrame(tedges), sg, sdg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output); (out / "data").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
    stage2 = Path(args.stage2)
    manifest = pd.read_csv(stage2 / "selected_37_station_manifest.csv", dtype={"MonitoringLocationIdentifier": str})
    selected = set(manifest.MonitoringLocationIdentifier.astype(str))
    raw = pd.read_csv(args.weekly, dtype={"MonitoringLocationIdentifier": str})
    raw = raw[raw.MonitoringLocationIdentifier.isin(selected)].copy()
    raw["date"] = pd.to_datetime(raw.MonitoringDate, dayfirst=True)
    raw["Value"] = pd.to_numeric(raw.Value, errors="coerce")
    wide = raw.pivot(index=["MonitoringLocationIdentifier", "date"], columns="IndicatorsName", values="Value").reset_index()
    wide = wide.merge(manifest[["MonitoringLocationIdentifier", "basin_id", "basin_name_zh", "LongitudeMeasure_WGS84", "LatitudeMeasure_WGS84", "MonitoringLocationDescriptionText"]], on="MonitoringLocationIdentifier", how="left")
    wide["year"] = wide.date.dt.year
    wide["iso_week"] = wide.date.dt.isocalendar().week.astype(int)
    wide["season"] = wide.iso_week.map(season_id)
    wide["split"] = wide.date.map(split_name)
    wide = wide[wide.split.notna()].copy()
    wide["complete4"] = wide[INDICATORS].notna().all(axis=1)

    # GB 3838 severity.
    for ind in INDICATORS: wide[f"severity_{ind}"] = wide[ind].map(lambda x, i=ind: severity(i, x))
    sev_cols = [f"severity_{i}" for i in INDICATORS]
    wide["static_bad_count"] = (wide[sev_cols] > 0).sum(axis=1)
    wide["static_max_severity"] = wide[sev_cols].max(axis=1)

    # Train-only robust baselines and explicit fallback provenance.
    long = wide.melt(id_vars=["MonitoringLocationIdentifier", "date", "basin_id", "year", "season"], value_vars=INDICATORS, var_name="indicator", value_name="value").dropna(subset=["value"])
    tr = long[long.year.between(2012, 2014)]
    def make_map(keys):
        rows, mp = [], {}
        for key, g in tr.groupby(keys):
            med, mad, n = robust_stats(g.value)
            if not isinstance(key, tuple): key = (key,)
            mp[key] = (med, mad, n)
        return mp
    m_sis = make_map(["MonitoringLocationIdentifier", "indicator", "season"])
    m_si = make_map(["MonitoringLocationIdentifier", "indicator"])
    m_bis = make_map(["basin_id", "indicator", "season"])
    m_g = make_map(["indicator"])
    floors = {"DO": 0.15, "CODMn": 0.15, "NH4N": 0.03, "pH": 0.08}
    param_rows, z_rows = [], []
    used_param = {}
    for r in long.itertuples(index=False):
        opts = [
            ("station_indicator_season", m_sis.get((r.MonitoringLocationIdentifier, r.indicator, int(r.season))), 8),
            ("station_indicator", m_si.get((r.MonitoringLocationIdentifier, r.indicator)), 12),
            ("basin_indicator_season", m_bis.get((r.basin_id, r.indicator, int(r.season))), 20),
            ("global_indicator", m_g.get((r.indicator,)), 1),
        ]
        chosen = None
        for src, val, min_n in opts:
            if val is not None and val[2] >= min_n and val[1] > 1e-12:
                chosen = (src, *val); break
        if chosen is None:
            src, val, _ = opts[-1]; chosen = (src, *val)
        src, med, mad, n = chosen
        scale = max(1.4826 * float(mad), floors[r.indicator])
        if r.indicator == "DO": z = (med - r.value) / scale
        elif r.indicator == "pH": z = abs(r.value - med) / scale
        else: z = (r.value - med) / scale
        z_rows.append({"MonitoringLocationIdentifier": r.MonitoringLocationIdentifier, "date": r.date, "indicator": r.indicator, "directional_z": z})
        pkey = (r.MonitoringLocationIdentifier, r.basin_id, r.indicator, int(r.season), src, med, mad, n, scale)
        used_param[pkey] = used_param.get(pkey, 0) + 1
    for k, cnt in used_param.items():
        st, basin, ind, season, src, med, mad, n, scale = k
        param_rows.append({"station_id": st, "basin_id": basin, "indicator": ind, "season": season, "source_level": src, "median": med, "mad": mad, "scale": scale, "fit_n": n, "application_rows": cnt})
    pd.DataFrame(param_rows).sort_values(["basin_id", "station_id", "indicator", "season"]).to_csv(out / "data/normalization_parameters.csv", index=False)
    zdf = pd.DataFrame(z_rows).pivot(index=["MonitoringLocationIdentifier", "date"], columns="indicator", values="directional_z").reset_index()
    zdf.columns = [c if c in ["MonitoringLocationIdentifier", "date"] else f"z_{c}" for c in zdf.columns]
    wide = wide.merge(zdf, on=["MonitoringLocationIdentifier", "date"], how="left")
    zcols = [f"z_{i}" for i in INDICATORS]
    wide["directional_z_max"] = wide[zcols].max(axis=1)
    wide["dynamic_bad_count"] = (wide[zcols] >= 3.5).sum(axis=1)
    wide["strong_event"] = (wide.directional_z_max >= 3.5) | ((wide.static_max_severity >= 2) & (wide.directional_z_max >= 2.5))
    wide["support_event"] = (wide.directional_z_max >= 2.5) & ((wide.static_bad_count >= 1) | (wide.dynamic_bad_count >= 1))
    wide["station_event_score"] = wide.directional_z_max.clip(lower=0) + 0.5 * wide.static_max_severity.clip(lower=0) + 0.25 * wide.dynamic_bad_count
    wide = wide.sort_values(["basin_id", "MonitoringLocationIdentifier", "date"])
    wide.to_csv(out / "data/station_week_features_and_labels.csv", index=False, date_format="%Y-%m-%d")

    # Templates and candidate pool.
    all_templates, all_tnodes, all_tedges = [], [], []
    projection = {}
    for basin_id in sorted(manifest.basin_id.unique()):
        nodes = pd.read_csv(stage2 / "graphs" / f"{basin_id}_nodes.csv", dtype={"station_ids": str, "node_id": str})
        edges = pd.read_csv(stage2 / "graphs" / f"{basin_id}_edges.csv", dtype={"source": str, "target": str})
        t, tn, te, sg, sdg = enumerate_templates(basin_id, nodes, edges)
        all_templates.append(t); all_tnodes.append(tn); all_tedges.append(te); projection[basin_id] = (sg, sdg)
    templates = pd.concat(all_templates, ignore_index=True)
    template_nodes = pd.concat(all_tnodes, ignore_index=True)
    template_edges = pd.concat(all_tedges, ignore_index=True)
    templates.to_csv(out / "data/candidate_templates.csv", index=False)
    template_nodes.to_csv(out / "data/candidate_template_nodes.csv", index=False)
    template_edges.to_csv(out / "data/candidate_template_edges.csv", index=False)

    rec = {(str(r.MonitoringLocationIdentifier), pd.Timestamp(r.date)): r for r in wide.itertuples(index=False)}
    candidate_rows, membership_rows = [], []
    ambiguity = defaultdict(lambda: {"positive": 0, "negative": 0, "ambiguous": 0, "anchor_incomplete": 0})
    cid = 0
    for trr in templates.itertuples(index=False):
        basin_id = trr.basin_id; sg, sdg = projection[basin_id]
        stations = str(trr.station_ids).split(";")
        dates = sorted(wide[wide.basin_id.eq(basin_id)].date.unique())
        for dd in dates:
            d = pd.Timestamp(dd); sp = split_name(d)
            if sp is None: continue
            anchor = [rec.get((st, d)) for st in stations]
            if any(x is None or not bool(x.complete4) for x in anchor):
                ambiguity[(basin_id, sp)]["anchor_incomplete"] += 1; continue
            strong = {}; support = {}; window_rows = []
            for st in stations:
                for delta in (-1, 0, 1):
                    wd = d + pd.Timedelta(days=7 * delta)
                    rr = rec.get((st, wd))
                    if rr is None: continue
                    window_rows.append(rr)
                    if bool(rr.strong_event):
                        if st not in strong or rr.station_event_score > strong[st].station_event_score: strong[st] = rr
                    if bool(rr.support_event):
                        if st not in support or rr.station_event_score > support[st].station_event_score: support[st] = rr
            coherent_pairs = []
            for a, b in itertools.combinations(sorted(strong), 2):
                if nx.shortest_path_length(sg, a, b) <= 3: coherent_pairs.append((a, b, "strong_strong"))
            if not coherent_pairs and strong and len(support) >= 2:
                for a in sorted(strong):
                    for b in sorted(support):
                        if a != b and nx.shortest_path_length(sg, a, b) <= 3:
                            coherent_pairs.append((a, b, "strong_support"))
            if coherent_pairs:
                label, label_name = 1, "positive"
            else:
                maxz = max([float(x.directional_z_max) for x in window_rows], default=-np.inf)
                maxsev = max([int(x.static_max_severity) for x in window_rows], default=-1)
                if not strong and not support and maxz < 2.0 and maxsev <= 1:
                    label, label_name = 0, "negative"
                else:
                    label, label_name = -1, "ambiguous"
            ambiguity[(basin_id, sp)][label_name] += 1
            if label < 0: continue
            cid += 1; candidate_id = f"C{cid:07d}"
            event_stations = sorted(set(strong) | set(support), key=lambda x: int(x))
            event_dates = []
            for st in event_stations:
                rr = strong.get(st) or support.get(st)
                event_dates.append(f"{st}:{pd.Timestamp(rr.date).date().isoformat()}")
            directed_consistent = 0
            for a, b, _ in coherent_pairs:
                ra, rb = strong.get(a) or support.get(a), strong.get(b) or support.get(b)
                if nx.has_path(sdg, a, b) and pd.Timestamp(ra.date) <= pd.Timestamp(rb.date) + pd.Timedelta(days=7): directed_consistent = 1
                if nx.has_path(sdg, b, a) and pd.Timestamp(rb.date) <= pd.Timestamp(ra.date) + pd.Timedelta(days=7): directed_consistent = 1
            maxz = max(float(x.directional_z_max) for x in window_rows)
            maxsev = max(int(x.static_max_severity) for x in window_rows)
            strength = sum(float((strong.get(st) or support.get(st)).station_event_score) for st in event_stations)
            candidate_rows.append({
                "candidate_id": candidate_id, "template_id": trr.template_id, "basin_id": basin_id,
                "anchor_date": d.date().isoformat(), "split": sp, "label": label,
                "station_count": len(stations), "station_ids": ";".join(stations),
                "strong_station_count": len(strong), "support_station_count": len(support),
                "event_station_ids": ";".join(event_stations), "event_station_dates": ";".join(event_dates),
                "coherent_pair_count": len(coherent_pairs), "directed_temporal_consistency": directed_consistent,
                "max_directional_z_window": maxz, "max_static_severity_window": maxsev,
                "label_strength": strength
            })
            for rr in anchor:
                membership_rows.append({
                    "candidate_id": candidate_id, "template_id": trr.template_id, "basin_id": basin_id,
                    "anchor_date": d.date().isoformat(), "split": sp, "label": label,
                    "station_id": str(rr.MonitoringLocationIdentifier), "station_name": rr.MonitoringLocationDescriptionText,
                    "DO": rr.DO, "CODMn": rr.CODMn, "NH4N": rr.NH4N, "pH": rr.pH,
                    "z_DO": rr.z_DO, "z_CODMn": rr.z_CODMn, "z_NH4N": rr.z_NH4N, "z_pH": rr.z_pH,
                    "static_max_severity": rr.static_max_severity, "strong_event_anchor": int(rr.strong_event),
                    "support_event_anchor": int(rr.support_event), "station_event_score_anchor": rr.station_event_score
                })
    candidates = pd.DataFrame(candidate_rows).sort_values(["split", "basin_id", "anchor_date", "candidate_id"])
    memberships = pd.DataFrame(membership_rows)

    # High-overlap temporal grouping and canonical representative selection.
    # Greedy bounded-span clusters are used instead of transitive union-find so
    # a chain of adjacent weeks cannot merge an entire season into one group.
    candidates["overlap_group_id"] = ""
    candidates["is_canonical"] = 0
    group_counter = 0
    for (basin, sp, label), idxs in candidates.groupby(["basin_id", "split", "label"]).groups.items():
        loc = candidates.loc[list(idxs)].copy().sort_values(["anchor_date", "station_count", "candidate_id"])
        gap = 14 if int(label) == 1 else 7
        clusters = []
        for ridx, row in loc.iterrows():
            d = pd.Timestamp(row.anchor_date); nodes = row.station_ids.split(";")
            best = None; best_j = -1.0
            for ci, cl in enumerate(clusters):
                if (d - cl["start_date"]).days > gap: continue
                jj = jaccard(nodes, cl["representative_nodes"])
                if jj >= 0.5 and jj > best_j:
                    best, best_j = ci, jj
            if best is None:
                clusters.append({"start_date": d, "representative_nodes": nodes, "members": [ridx]})
            else:
                clusters[best]["members"].append(ridx)
        for cl in clusters:
            group_counter += 1; gid = f"G{group_counter:06d}"
            orig = cl["members"]
            candidates.loc[orig, "overlap_group_id"] = gid
            block = candidates.loc[orig].copy()
            if int(label) == 1:
                block = block.sort_values(["label_strength", "strong_station_count", "station_count", "anchor_date"], ascending=[False, False, True, True])
            else:
                block = block.sort_values(["max_directional_z_window", "station_count", "anchor_date"], ascending=[True, True, True])
            candidates.loc[block.index[0], "is_canonical"] = 1
    group_sizes = candidates.groupby("overlap_group_id").size().rename("overlap_group_size")
    candidates = candidates.merge(group_sizes, on="overlap_group_id", how="left")
    candidates["group_weight"] = 1.0 / candidates["overlap_group_size"].clip(lower=1)
    candidates["recommended_use"] = np.where(candidates["split"].eq("train"), "train_full_group_weighted", np.where(candidates["is_canonical"].eq(1), "validation_test_canonical", "exclude_from_primary_metrics"))
    candidates.to_csv(out / "data/candidate_pool_unambiguous.csv", index=False)
    memberships = memberships.merge(candidates[["candidate_id", "overlap_group_id", "overlap_group_size", "group_weight", "is_canonical", "recommended_use"]], on="candidate_id", how="left")
    memberships.to_csv(out / "data/candidate_station_membership.csv", index=False)
    canonical = candidates[candidates.is_canonical.eq(1)].copy()
    canonical.to_csv(out / "data/canonical_strict_dataset.csv", index=False)
    canonical_ids = set(canonical.candidate_id)
    memberships[memberships.candidate_id.isin(canonical_ids)].to_csv(out / "data/canonical_station_membership.csv", index=False)
    formal = candidates[candidates.split.eq("train") | (candidates.split.isin(["validation", "test"]) & candidates.is_canonical.eq(1))].copy()
    formal["formal_role"] = np.where(formal.split.eq("train"), "fit_group_weighted", np.where(formal.split.eq("validation"), "tune_canonical", "report_canonical"))
    formal["formal_sample_weight"] = np.where(formal.split.eq("train"), formal.group_weight, 1.0)
    formal.to_csv(out / "data/formal_experiment_index.csv", index=False)

    # Summaries and audits.
    summary = candidates.groupby(["split", "basin_id", "label"]).size().rename("candidate_count").reset_index()
    summary["label_name"] = summary.label.map({0: "negative", 1: "positive"})
    csummary = canonical.groupby(["split", "basin_id", "label"]).size().rename("canonical_count").reset_index()
    summary = summary.merge(csummary, on=["split", "basin_id", "label"], how="left").fillna({"canonical_count": 0})
    summary.to_csv(out / "data/candidate_split_basin_summary.csv", index=False)
    amb_rows = []
    for (basin, sp), vals in sorted(ambiguity.items()):
        total = sum(vals.values())
        amb_rows.append({"basin_id": basin, "split": sp, **vals, "all_generated": total,
                         "accepted_rate": (vals["positive"] + vals["negative"]) / total if total else 0})
    pd.DataFrame(amb_rows).to_csv(out / "data/label_acceptance_audit.csv", index=False)
    examples = pd.concat([
        candidates[candidates.label.eq(1)].sort_values("label_strength", ascending=False).groupby(["basin_id", "split"]).head(3),
        candidates[candidates.label.eq(0)].sort_values("max_directional_z_window").groupby(["basin_id", "split"]).head(3)
    ]).sort_values(["basin_id", "split", "label"], ascending=[True, True, False])
    examples.to_csv(out / "data/label_examples_for_manual_review.csv", index=False)

    # Threshold sensitivity: count station events only (does not alter frozen labels).
    sens = []
    for strong_z in [3.0, 3.5, 4.0]:
        for support_z in [2.0, 2.5, 3.0]:
            temp = wide.copy()
            sflag = (temp.directional_z_max >= strong_z) | ((temp.static_max_severity >= 2) & (temp.directional_z_max >= support_z))
            pflag = (temp.directional_z_max >= support_z) & ((temp.static_bad_count >= 1) | (temp.dynamic_bad_count >= 1))
            for (sp, basin), g in temp.assign(_s=sflag, _p=pflag).groupby(["split", "basin_id"]):
                sens.append({"strong_z": strong_z, "support_z": support_z, "split": sp, "basin_id": basin,
                             "strong_station_weeks": int(g._s.sum()), "support_station_weeks": int(g._p.sum()), "station_weeks": len(g)})
    pd.DataFrame(sens).to_csv(out / "data/station_label_threshold_sensitivity.csv", index=False)

    # Optional diagnostic figures. These figures are not used by data
    # construction, weak labeling, model training, or formal evaluation.
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print(
            "[WARN] matplotlib is unavailable; "
            "optional Stage 3 SVG figures were skipped"
        )
    else:
        order = ["train", "validation", "test"]
        plot = (
            canonical.groupby(["split", "label"])
            .size()
            .unstack(fill_value=0)
            .reindex(order)
        )
        ax = plot.rename(
            columns={0: "negative", 1: "positive"}
        ).plot(kind="bar", figsize=(7.2, 4.5))
        ax.set_xlabel("Temporal split")
        ax.set_ylabel("Canonical candidates")
        ax.set_title("Stage 3 canonical weak-label distribution")
        plt.tight_layout()
        plt.savefig(
            out / "figures/fig_stage3_canonical_label_distribution.svg"
        )
        plt.close()

        rate = (
            canonical.groupby(["basin_id", "split"])
            .label.mean()
            .unstack()
            .reindex(columns=order)
        )
        ax = rate.plot(kind="bar", figsize=(9, 4.8))
        ax.set_xlabel("Basin network")
        ax.set_ylabel("Positive fraction")
        ax.set_ylim(0, 1)
        ax.set_title(
            "Positive fraction after overlap-group canonicalization"
        )
        plt.tight_layout()
        plt.savefig(
            out / "figures/fig_stage3_basin_positive_fraction.svg"
        )
        plt.close()

    # Machine-readable manifest.
    manifest_out = {
        "created_by": "build_stage3_weak_labels.py", "station_count": int(wide.MonitoringLocationIdentifier.nunique()),
        "station_week_rows": int(len(wide)), "template_count": int(len(templates)),
        "unambiguous_candidate_count": int(len(candidates)), "canonical_candidate_count": int(len(canonical)),
        "positive_unambiguous": int((candidates.label == 1).sum()), "negative_unambiguous": int((candidates.label == 0).sum()),
        "positive_canonical": int((canonical.label == 1).sum()), "negative_canonical": int((canonical.label == 0).sum()),
        "formal_experiment_rows": int(len(formal)),
        "warning": "Weak supervision only; not official pollution-event labels."
    }
    (out / "data/stage3_manifest.json").write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest_out, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
