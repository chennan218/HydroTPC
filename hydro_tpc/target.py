"""Label-free target feature construction; target labels are opened only after inference."""

def load_features(target, basin, center, scale, device):
    """Construct target graph without exposing target labels to model.prepare()."""
    import numpy as np
    import torch
    from hydro_tpc.engine.tpc.topology import build_pairs
    with np.load(target, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files if k not in ("labels", "weights")}
    n = len(d["node_year"])
    dates = d["node_dates"]
    width = int((dates == dates[0]).sum())
    if width == 0 or n % width or any((dates[i:i + width] != dates[i]).any() for i in range(0, n, width)):
        raise ValueError("Target snapshots have inconsistent station width")
    slots = d["context"][:width, 7] > .5
    if not np.array_equal(d["context"][:, 7] > .5, np.tile(slots, n // width)):
        raise ValueError("Physical station slots changed across snapshots")
    for edge_key in ("edges", "evidence_edges"):
        u, v = d[edge_key]
        if np.any(dates[u] != dates[v]):
            raise ValueError("Cross-snapshot target edge")
    for i, ids in enumerate(d["candidates"]):
        if np.any(dates[ids[ids >= 0]] != d["candidate_dates"][i]):
            raise ValueError("Cross-snapshot target candidate")
    c = np.asarray(center, np.float32)
    s = np.asarray(scale, np.float32)
    g = {"basin": basin, "groups": d["groups"], "dates": d["candidate_dates"],
         "candidate_ids": d["candidate_ids"],
         "reference_groups": np.array([basin + ":" + x for x in d["candidate_dates"]]),
         "values": torch.tensor(np.clip(((d["values"] - c) / s) * d["observed"], -20, 20), device=device),
         "physical_width": width, "snapshot_count": n // width,
         "physical_station_slots": slots,
         "training_nodes": torch.tensor(d["node_year"] <= 2014, device=device)}
    for k in ("observed", "context", "edge_length", "evidence_length"):
        g[k] = torch.tensor(d[k], dtype=torch.float32, device=device)
    for k in ("edges", "evidence_edges", "candidates", "node_year", "candidate_year"):
        g[k] = torch.tensor(d[k], dtype=torch.long, device=device)
    g["train"] = torch.zeros(len(d["candidate_year"]), dtype=torch.bool, device=device)
    g["val"] = g["candidate_year"] == 2015
    if not bool(g["val"].any()):
        raise ValueError("Empty held-out test year")
    m = torch.zeros((len(d["candidates"]), n), device=device)
    ids = g["candidates"]
    row = torch.arange(len(ids), device=device)[:, None].expand_as(ids)
    m[row[ids >= 0], ids[ids >= 0]] = 1
    g["membership"] = m
    g["background_normal"] = torch.zeros(n, dtype=torch.bool, device=device)
    u, v = g["evidence_edges"]
    g["edge_internal"] = m[:, u] * m[:, v]
    g["edge_incoming"] = (1 - m[:, u]) * m[:, v]
    g["edge_outgoing"] = m[:, u] * (1 - m[:, v])
    size = m.sum(1).clamp_min(1)
    coverage = m @ g["observed"][:, 1] / size[:, None]
    g["reference_context"] = torch.cat([m @ g["context"] / size[:, None],
                                         coverage, size.log()[:, None] / 5], dim=1)
    raw = {k: d[k] for k in ("node_dates", "context", "edges", "edge_length", "candidates")}
    arrays, _ = build_pairs(raw, basin)
    for key, value in arrays.items():
        g[key] = torch.tensor(value, device=device)
    return g
