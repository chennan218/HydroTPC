"""Static station-pair projection. Labels and model scores are not arguments."""
import hashlib
import heapq
from itertools import combinations

import numpy as np


def nearest_stations(adjacency, station, start):
    distances = {int(start): 0.0}
    queue = [(0.0, int(start))]
    terminals, transit = {}, set()
    while queue:
        distance, node = heapq.heappop(queue)
        if distance > distances[node] + 1e-10:
            continue
        if node != start and station[node]:
            terminals[node] = distance
            continue
        if node != start:
            transit.add(node)
        for nxt, length in adjacency[node]:
            candidate = distance + length
            if candidate < distances.get(nxt, float("inf")):
                distances[nxt] = candidate
                heapq.heappush(queue, (candidate, nxt))
    return terminals, transit


def static_relations(edges, lengths, station):
    n = len(station)
    directed, undirected = [[] for _ in range(n)], [[] for _ in range(n)]
    for (u, v), length in zip(edges.T, lengths):
        u, v = int(u), int(v)
        directed[u].append((v, float(length)))
        undirected[u].append((v, float(length)))
        undirected[v].append((u, float(length)))
    down, transit, near = {}, {}, {}
    for node in np.flatnonzero(station):
        down[node], transit[node] = nearest_stations(directed, station, node)
        near[node], _ = nearest_stations(undirected, station, node)
    relations = {}
    for u in sorted(near):
        for v, distance in near[u].items():
            if u >= v:
                continue
            uv, vu = v in down[u], u in down[v]
            if uv != vu:
                kind, orientation = 0, 1 if uv else -1  # upstream first
            elif not uv and not vu and (transit[u] & transit[v]):
                kind, orientation = 1, 0  # common downstream unmeasured junction
            else:
                kind, orientation = 2, 0  # other undirected/mutually reachable
            meta = np.zeros(4, np.float32)
            meta[kind] = 1
            meta[3] = np.log1p(distance) / 10
            relations[(u, v)] = (meta, orientation)
    return relations


def build_pairs(raw, basin, permutation_seed=20261003):
    dates = raw["node_dates"]
    base_n = int(np.sum(dates == dates[0]))
    if len(dates) % base_n:
        raise ValueError("Inconsistent snapshots")
    station = raw["context"][:base_n, 7] > 0.5
    u, v = raw["edges"]
    first = u < base_n
    if np.any(v[first] >= base_n):
        raise ValueError("Cross-snapshot topology")
    lengths = np.expm1(raw["edge_length"][first].astype(float) * 10)
    relations = static_relations(raw["edges"][:, first], lengths, station)
    lists = []
    for candidate in raw["candidates"]:
        ids = candidate[candidate >= 0]
        measured = sorted(int(i) for i in ids if station[int(i) % base_n])
        lists.append(list(combinations(measured, 2)))
    k = max(1, max(map(len, lists)))
    c = len(lists)
    pairs = np.zeros((c, k, 2), np.int64)
    slots = np.zeros((c, k), bool)
    valid = np.zeros((c, k), bool)
    meta = np.zeros((c, k, 4), np.float32)
    orientation = np.zeros((c, k), np.int64)
    for i, entries in enumerate(lists):
        for j, (a, b) in enumerate(entries):
            if dates[a] != dates[b]:
                raise ValueError("Cross-snapshot pair")
            pairs[i, j] = (a, b)
            slots[i, j] = True
            relation = relations.get((a % base_n, b % base_n))
            if relation is not None:
                valid[i, j] = True
                meta[i, j], orientation[i, j] = relation
    # Fixed candidate-local metadata shuffle. Relation counts and distance multiset
    # are preserved. Directed endpoints also flip with an independent fair coin.
    # Candidate IDs, labels, event metadata and scores are never used.
    basin_seed = int.from_bytes(hashlib.sha256(basin.encode()).digest()[:4], "little")
    rng = np.random.default_rng((permutation_seed + basin_seed) % (2 ** 32))
    perm_meta, perm_valid, perm_orientation = meta.copy(), valid.copy(), orientation.copy()
    for i, entries in enumerate(lists):
        size = len(entries)
        order = rng.permutation(size)
        perm_meta[i, :size] = meta[i, order]
        perm_valid[i, :size] = valid[i, order]
        perm_orientation[i, :size] = orientation[i, order] * rng.choice([-1, 1], size=size)
    changed = np.any(perm_meta != meta, axis=2) | (perm_valid != valid) | (perm_orientation != orientation)
    report = {"candidate_count": c, "max_pair_slots": k,
        "actual_pair_slots": int(slots.sum()), "real_topological_pairs": int(valid.sum()),
        "permuted_metadata_changed_slots": int((changed & slots).sum()),
        "changed_slot_fraction": float((changed & slots).sum() / max(1, slots.sum())),
        "permutation_seed": permutation_seed,
        "permutation_limitation": "Small candidates and symmetric relations may be unchanged; this is a metadata assignment control, not a physically valid alternative river network"}
    return {"pair_ids": pairs, "pair_slots": slots, "pair_real_valid": valid,
            "pair_real_meta": meta, "pair_real_orientation": orientation,
            "pair_perm_valid": perm_valid, "pair_perm_meta": perm_meta,
            "pair_perm_orientation": perm_orientation}, report
