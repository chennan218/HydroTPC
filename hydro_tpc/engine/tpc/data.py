from pathlib import Path

import numpy as np
import torch

from .sources import load_sources
from .topology import build_pairs


def load_data(directory, device, holdout):
    graphs, audit = load_sources(directory, holdout, device)
    reports = {}
    for g in graphs:
        with np.load(Path(directory) / (g["basin"] + ".npz"), allow_pickle=False) as z:
            # Restrict topology builder arguments to these non-label fields.
            raw = {k: z[k] for k in ("node_dates", "context", "edges", "edge_length", "candidates")}
        arrays, reports[g["basin"]] = build_pairs(raw, g["basin"])
        for key, array in arrays.items():
            g[key] = torch.tensor(array, device=device)
    audit["pair_projection"] = reports
    audit["topology_builder_inputs"] = ["node_dates", "context", "edges", "edge_length", "candidates"]
    audit["source_protocol_frozen"] = True
    return graphs, audit
