"""Leakage-guarded source splits and deterministic missingness views."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


CANDIDATE_KEYS = (
    "groups", "dates", "candidate_ids", "reference_groups", "labels", "weights",
    "candidates", "candidate_year", "train", "val", "membership",
    "reference_context", "edge_internal", "edge_incoming", "edge_outgoing",
)


def _uniform(seed, basin, mode, station, indicator="station"):
    key = f"{seed}|{basin}|{mode}|{station}|{indicator}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


def attach_physical_info(graphs, project):
    data = Path(project) / "data"
    reports = {}
    for graph in graphs:
        with np.load(data / f"{graph['basin']}.npz", allow_pickle=False) as source:
            dates = source["node_dates"]
            width = int(np.sum(dates == dates[0]))
            if len(dates) % width:
                raise RuntimeError("Unequal snapshot widths")
            slots = source["context"][:width, 7] > 0.5
            if not np.array_equal(
                source["context"][:, 7] > 0.5, np.tile(slots, len(dates) // width)
            ):
                raise RuntimeError("Physical station slots changed across snapshots")
            years = np.asarray([int(str(value)[:4]) for value in dates])
            graph["physical_width"] = width
            graph["snapshot_count"] = len(dates) // width
            graph["physical_station_slots"] = slots
            graph["training_nodes"] = torch.from_numpy(years <= 2014).to(graph["values"].device)
            src, dst = graph["edges"]
            if not torch.equal(graph["training_nodes"][src], graph["training_nodes"][dst]):
                raise RuntimeError("An edge crosses the training/validation time boundary")
            reports[graph["basin"]] = {
                "physical_width": width,
                "snapshot_count": graph["snapshot_count"],
                "station_slots": int(slots.sum()),
            }
    return reports


def _slice_candidates(graph, ids):
    out = dict(graph)
    numpy_ids = ids.detach().cpu().numpy()
    for key in CANDIDATE_KEYS:
        if key not in graph:
            continue
        value = graph[key]
        out[key] = value[numpy_ids] if isinstance(value, np.ndarray) else value[ids]
    return out


def _keep_mask(graph, mode, removal, mask_seed, prefix):
    width = graph["physical_width"]
    keep = np.ones((width, 4), dtype=bool)
    for station in np.flatnonzero(graph["physical_station_slots"]):
        if mode == "station":
            keep[station] = _uniform(
                mask_seed, graph["basin"], prefix + "_station", int(station)
            ) >= removal
        elif mode == "station_indicator":
            for indicator in range(4):
                keep[station, indicator] = _uniform(
                    mask_seed, graph["basin"], prefix + "_indicator",
                    int(station), indicator,
                ) >= removal
        else:
            raise ValueError("Unknown missingness mode: " + str(mode))
    return torch.from_numpy(np.tile(keep, (graph["snapshot_count"], 1))).to(
        graph["values"].device
    )


def training_view(graph, mode, removal, mask_seed):
    """Return training candidates and erase every 2015 node feature before forward."""
    ids = torch.where(graph["train"])[0]
    out = _slice_candidates(graph, ids)
    node_keep = _keep_mask(graph, mode, removal, mask_seed, "hydro_tpc_train")
    node_keep = node_keep & graph["training_nodes"][:, None]
    out["observed"] = graph["observed"] * node_keep[:, None, :]
    out["values"] = graph["values"] * node_keep[:, None, :]
    out["context"] = graph["context"] * graph["training_nodes"][:, None]
    if not bool(out["train"].all()) or bool(out["val"].any()):
        raise RuntimeError("Training candidate slice failed")
    forbidden = ~graph["training_nodes"]
    if bool(out["observed"][forbidden].any()) or bool(out["values"][forbidden].any()):
        raise RuntimeError("Validation-year measurements leaked into training")
    if bool(out["context"][forbidden].any()):
        raise RuntimeError("Validation-year context leaked into training")
    return out


def validation_view(graph, mode="station", removal=0.0, mask_seed=0):
    """Mask the full graph, then retain only 2015 candidates for evaluation."""
    broadcast = _keep_mask(graph, mode, removal, mask_seed, "hydro_tpc_validation")
    changed = dict(graph)
    changed["observed"] = graph["observed"] * broadcast[:, None, :]
    changed["values"] = graph["values"] * broadcast[:, None, :]
    ids = torch.where(graph["val"])[0]
    out = _slice_candidates(changed, ids)
    if not bool(out["val"].all()) or bool(out["train"].any()):
        raise RuntimeError("Validation candidate slice failed")
    return out


def load_source_graphs(project, device, holdout):
    project = Path(project)
    from .engine.tpc.data import load_data

    graphs, audit = load_data(project / "data", device, holdout)
    audit = dict(audit)
    audit["physical_graphs"] = attach_physical_info(graphs, project)
    audit["training_split"] = "candidate years 2012-2014; all 2015 node inputs erased"
    audit["validation_split"] = "candidate year 2015"
    return graphs, audit
