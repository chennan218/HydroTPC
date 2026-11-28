"""Source-only normalization and graph loading; no held-out NPZ is opened."""
import hashlib
from pathlib import Path

import numpy as np
import torch

DATA_BASINS = ["CN_PEARL_RIVER", "CN_TAIHU_NETWORK",
               "CN_YELLOW_RIVER", "CN_YISHUSI_NETWORK"]


def load_sources(directory, holdout, device):
    if holdout in DATA_BASINS:
        raise ValueError("External target overlaps the fixed source set")
    directory = Path(directory)
    records, hashes = [], {}
    for basin in DATA_BASINS:
        path = directory / (basin + ".npz")
        hashes[basin] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        if np.max(d["candidate_year"]) > 2015 or np.max(d["node_year"]) > 2015:
            raise ValueError("2016+ data are forbidden in the frozen screening protocol")
        d["basin"] = basin
        records.append(d)
    centers, scales = [], []
    for j in range(4):
        vals = np.concatenate([d["values"][:, :, j][
            (d["observed"][:, :, j] > 0) & (d["node_year"][:, None] <= 2014)] for d in records])
        if len(vals) == 0:
            raise ValueError("No source training observations for indicator " + str(j))
        centers.append(float(np.median(vals)))
        scales.append(float(max((np.percentile(vals, 75) - np.percentile(vals, 25)) / 1.349, 0.05)))
    center, scale = np.array(centers, np.float32), np.array(scales, np.float32)
    graphs = []
    for d in records:
        g = {"basin": d["basin"], "groups": d["groups"], "dates": d["candidate_dates"],
             "candidate_ids": d["candidate_ids"],
             "reference_groups": np.array([d["basin"] + ":" + date for date in d["candidate_dates"]])}
        normalized = ((d["values"] - center) / scale) * d["observed"]
        # Clip only normalized numerical extremes, identically for all methods.
        normalized = np.clip(normalized, -20, 20)
        g["values"] = torch.tensor(normalized, device=device)
        for k in ["observed", "context", "edge_length", "evidence_length", "labels", "weights"]:
            g[k] = torch.tensor(d[k], dtype=torch.float32, device=device)
        for k in ["edges", "evidence_edges", "candidates", "node_year", "candidate_year"]:
            g[k] = torch.tensor(d[k], dtype=torch.long, device=device)
        g["train"] = g["candidate_year"] <= 2014
        g["val"] = g["candidate_year"] == 2015
        if not g["train"].any() or not g["val"].any():
            raise ValueError("Empty source split")
        if set(d["groups"][d["candidate_year"] <= 2014]) & set(d["groups"][d["candidate_year"] == 2015]):
            raise ValueError("Overlapping weak-label groups across train/validation")
        for edge_key in ["edges", "evidence_edges"]:
            u, v = d[edge_key]
            if np.any(d["node_dates"][u] != d["node_dates"][v]):
                raise ValueError("Edges connect different time snapshots")
        for i, ids_np in enumerate(d["candidates"]):
            if np.any(d["node_dates"][ids_np[ids_np >= 0]] != d["candidate_dates"][i]):
                raise ValueError("Candidate contains nodes from another date")
        C, N = len(g["labels"]), len(g["values"])
        membership = torch.zeros((C, N), device=device)
        ids = g["candidates"]
        row = torch.arange(C, device=device)[:, None].expand_as(ids)
        membership[row[ids >= 0], ids[ids >= 0]] = 1
        g["membership"] = membership
        positive = (membership[g["train"] & (g["labels"] > .5)].sum(0) > 0)
        negative = (membership[g["train"] & (g["labels"] < .5)].sum(0) > 0)
        # Conservative weak-normal mask: never fit background on any positive-member node.
        g["background_normal"] = negative & ~positive & (g["node_year"] <= 2014)
        u, v = g["evidence_edges"]
        g["edge_internal"] = membership[:, u] * membership[:, v]
        g["edge_incoming"] = (1 - membership[:, u]) * membership[:, v]
        g["edge_outgoing"] = membership[:, u] * (1 - membership[:, v])
        size = membership.sum(1).clamp_min(1)
        coverage = membership @ g["observed"][:, 1] / size[:, None]
        g["reference_context"] = torch.cat([membership @ g["context"] / size[:, None],
                                            coverage, size.log()[:, None] / 5], dim=1)
        graphs.append(g)
    audit = {"holdout_not_opened": holdout, "source_basins": [g["basin"] for g in graphs],
             "train_years": [2012, 2013, 2014], "source_val_year": 2015,
             "normalization_fit": "observed source-training concentrations only",
             "center": centers, "scale": scales, "source_npz_sha256": hashes,
             "background_normal_nodes": {g["basin"]: int(g["background_normal"].sum()) for g in graphs},
             "split_overlap_group_intersection": 0, "snapshot_edge_and_membership_checks": "passed",
             "evidence_pairs": {g["basin"]: int(g["evidence_edges"].shape[1]) for g in graphs},
             "warning": "Original weak window labels, not official event annotations or causal forecast labels."}
    return graphs, audit
