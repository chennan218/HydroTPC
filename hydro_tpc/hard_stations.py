"""Deterministic station-block masks from training geometry; no class labels."""
from collections import deque
import numpy as np

KINDS=('candidate','upstream','connected')
REMOVALS=(.5,.7)
VARIANTS=(0,1)


def distances(start,adjacency):
    distance={int(start):0};queue=deque([int(start)])
    while queue:
        u=queue.popleft()
        for v in sorted(adjacency[u]):
            if v not in distance:distance[v]=distance[u]+1;queue.append(v)
    return distance


def station_mask(width,station_slots,base_edges,training_candidates,kind,removal,variant):
    if kind not in KINDS or not 0<removal<1:raise ValueError('Invalid mask specification')
    slots=np.asarray(station_slots,bool);assert slots.shape==(width,)
    stations=np.flatnonzero(slots).tolist();assert stations
    forward=[set() for _ in range(width)];backward=[set() for _ in range(width)]
    for u,v in np.asarray(base_edges,dtype=int).reshape(2,-1).T:
        assert 0<=u<width and 0<=v<width
        forward[u].add(v);backward[v].add(u)
    undirected=[a|b for a,b in zip(forward,backward)]
    # Variant rotates the station anchor without relying on basin identity.
    anchor=stations[int(variant)%len(stations)]
    priority=[]
    if kind=='candidate':
        templates=sorted({tuple(sorted(set(int(x)%width for x in row if x>=0)&set(stations)))
                          for row in np.asarray(training_candidates)})
        templates=sorted((t for t in templates if t),key=lambda t:(-len(t),t))
        if templates:
            priority=list(templates[int(variant)%len(templates)])
            offset=int(variant)%len(priority);priority=priority[offset:]+priority[:offset]
            anchor=priority[0]
    elif kind=='upstream':
        ranked=sorted(stations,key=lambda s:(-len(distances(s,backward)),s))
        anchor=ranked[int(variant)%len(ranked)]
    d=distances(anchor,backward if kind=='upstream' else undirected)
    # Upstream stations first; disconnected ones are only deterministic fillers.
    ordered=priority+[s for s in sorted(stations,key=lambda s:(d.get(s,width+1),(s-anchor)%width)) if s not in priority]
    count=max(1,min(len(stations),int(np.ceil(removal*len(stations)))))
    dropped=ordered[:count];keep=np.ones(width,dtype=bool);keep[dropped]=False
    assert not ((~keep)&(~slots)).any()
    return keep,dict(kind=kind,requested_removal=float(removal),variant=int(variant),
        anchor=int(anchor),station_count=len(stations),dropped_stations=list(map(int,dropped)),
        actual_removal=len(dropped)/len(stations),labels_used=False)
