"""Physical graph conversion identical to the prior external NPZ source replay."""
import math
import numpy as np


def structure(nodes, edges):
    index = {r['node_id']: i for i, r in enumerate(nodes)}
    n = len(nodes)
    station = {}
    context = np.zeros((n, 11), np.float32)
    for i, r in enumerate(nodes):
        typ = r['node_type']
        is_station = 'station' in typ
        if is_station:
            assert len(r['station_ids'].split(';')) == 1
            station[i] = str(int(float(r['station_ids'])))
        context[i, 2:] = [float(r['ord_stra']) / 10,
                          math.log1p(float(r['dis_av_cms'])) / 10,
                          math.log1p(float(r['upland_skm'])) / 15,
                          float(r['in_degree_raw']) / 4,
                          float(r['out_degree_raw']) / 4,
                          float(is_station),
                          float(not is_station and 'confluence' in typ),
                          float(not is_station and 'confluence' not in typ and 'outlet' in typ), 0]
    edge = np.array([(index[r['source']], index[r['target']]) for r in edges], np.int64).T
    lengths = np.array([float(r['length_km']) for r in edges], np.float64)
    adj = {i: [] for i in range(n)}
    for (u, v), length in zip(edge.T, lengths):
        adj[int(u)].append((int(v), float(length)))
    assert all(len(v) <= 1 for v in adj.values())
    evidence, evidence_length = [], []
    for start in sorted(station):
        current, length, seen = start, 0, {start}
        while adj[current]:
            nxt, d = adj[current][0]
            length += d
            assert nxt not in seen
            if nxt in station:
                evidence.append((start, nxt))
                evidence_length.append(math.log1p(length) / 10)
                break
            seen.add(nxt)
            current = nxt
    evidence = np.array(evidence, np.int64).reshape(-1, 2).T
    return (station, context, edge, np.log1p(lengths).astype(np.float32) / 10,
            evidence, np.array(evidence_length, np.float32))
