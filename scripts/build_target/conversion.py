#!/usr/bin/env python3
"""Exact source-compatible candidate converter, parameterized by frozen basin."""
from __future__ import annotations
import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "original"

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def convert(out, basin, stations):
    # Reuse the independently replayed source-compatible feature / graph constructor.
    old = module("original_features", ORIGINAL / "features.py")
    ext = module("external_structure", ROOT / "structure.py")
    stage2 = out / "stage2" / "graphs"
    stage3 = out / "stage3" / "data"
    nodes = old.table(stage2 / (basin + "_nodes.csv"))
    edges = old.table(stage2 / (basin + "_edges.csv"))
    st, static, edge, el, ee, eel = ext.structure(nodes, edges)
    n = len(nodes)
    lookup_rows = old.table(stage3 / "station_week_features_and_labels.csv")
    lookup = {(r["MonitoringLocationIdentifier"], r["date"]): r for r in lookup_rows}
    pool = old.table(stage3 / "candidate_pool_unambiguous.csv")
    template = old.table(stage3 / "candidate_template_nodes.csv")
    index = {r["node_id"]: i for i, r in enumerate(nodes)}
    tm = {}
    for r in template:
        if r["basin_id"] == basin:
            tm.setdefault(r["template_id"], set()).add(index[r["node_id"]])
    # Keep historical candidate snapshots so frozen evaluator's <=2014 guard passes.
    def same_source_split(r):
        when = old.date(r["anchor_date"])
        for lag in (-7, 7):
            other = when + dt.timedelta(days=lag)
            if other.year < 2012 or other.year > 2015 or (when.year <= 2014) != (other.year <= 2014):
                return False
        return True

    rows = [r for r in pool if r["basin_id"] == basin
            and 2012 <= old.date(r["anchor_date"]).year <= 2015 and same_source_split(r)]
    rows.sort(key=lambda r: (r["anchor_date"], int(r["station_count"]), r["candidate_id"]))
    if not rows or not any(old.date(r["anchor_date"]).year == 2015 for r in rows):
        raise ValueError("No 2015 unambiguous candidates under the original Stage3 rule")
    dates = sorted({old.date(r["anchor_date"]) for r in rows})
    di = {str(d): i for i, d in enumerate(dates)}
    v, o, c = old.features(dates, n, st, lookup, static)
    width = max(map(len, tm.values()))
    candidates = np.full((len(rows), width), -1, np.int64)
    for i, r in enumerate(rows):
        members = sorted(tm[r["template_id"]])
        assert {st[j] for j in members if j in st} == set(r["station_ids"].split(";"))
        assert all(lookup[(s, r["anchor_date"])]["complete4"] == "True"
                   for s in r["station_ids"].split(";"))
        candidates[i, :len(members)] = np.array(members) + di[r["anchor_date"]] * n
    # Source guard groups within the full train partition (2012-14) and
    # validation partition (2015), including calendar-contained year crossings.
    groups = np.empty(len(rows), dtype=object)
    weights = np.empty(len(rows), np.float32)
    for partition in ("train", "validation"):
        ix = [i for i, r in enumerate(rows) if (old.date(r["anchor_date"]).year <= 2014) == (partition == "train")]
        if ix:
            g, w, _ = old.group_weights([rows[i] for i in ix], basin, partition)
            part_code = "train" if partition == "train" else "val"
            groups[ix] = [f"{basin}:D2_{part_code}_{int(str(item).rsplit('G', 1)[-1]):06d}" for item in g]
            weights[ix] = w
    a = dict(values=v, observed=o, context=c,
             node_year=np.repeat([d.year for d in dates], n).astype(np.int64),
             node_dates=np.repeat([str(d) for d in dates], n),
             candidates=candidates,
             labels=np.array([int(r["label"]) for r in rows], np.float32),
             weights=weights, groups=np.asarray(groups, dtype=str),
             candidate_year=np.array([old.date(r["anchor_date"]).year for r in rows], np.int64),
             candidate_dates=np.array([r["anchor_date"] for r in rows]),
             candidate_ids=np.array([r["candidate_id"] for r in rows]))
    for key, lk, x, xl in (("edges", "edge_length", edge, el),
                           ("evidence_edges", "evidence_length", ee, eel)):
        a[key] = np.concatenate([x + i * n for i in range(len(dates))], axis=1)
        a[lk] = np.tile(xl, len(dates))
    dest = out / (basin + ".npz")
    np.savez_compressed(dest, **a)
    write(out / "BUILD_AUDIT.json", {
        "basin": basin, "station_ids": list(stations), "topology_survey_sha256": sha(out / "TOPOLOGY_SURVEY.json"),
        "original_stage2_sha256": sha(ORIGINAL / "stage2.py"),
        "original_stage3_sha256": sha(ORIGINAL / "stage3.py"),
        "source_compatible_features_sha256": sha(ORIGINAL / "features.py"),
        "source_compatible_structure_sha256": sha(ROOT / "structure.py"),
        "weekly_sha256": json.loads((out / "TOPOLOGY_SURVEY.json").read_text())["weekly_sha256"],
        "npz_sha256": sha(dest), "candidate_count_by_year": {str(y): int((a["candidate_year"] == y).sum()) for y in range(2012, 2016)},
        "labels": "Original Stage3 weak labels, never used for basin choice or model fitting",
        "stage3_pool_sha256": sha(stage3 / "candidate_pool_unambiguous.csv"),
        "stage3_station_sha256": sha(stage3 / "station_week_features_and_labels.csv"),
        "note": "Frozen geometry candidate; prior-use and catchment identity review remain required before formal evaluation."})

