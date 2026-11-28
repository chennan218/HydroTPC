"""Pinned author implementations plus the author-confirmed PGLEN GPEN."""
import importlib.util
from collections import deque
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
MODELS=('mlp','gcn','subgnn','gpen','graphgps','glass','wlks')
def archived():
    path=ROOT/'upstream/gpen_author/models.py'
    spec=importlib.util.spec_from_file_location('author_provided_gpen',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def directed_depth(edges,count):
    # Multi-source directed shortest distance. Unreachable cyclic components
    # receive deterministic fallback roots; graph-only, without labels.
    src,dst=edges.detach().cpu().tolist();adj=[[] for _ in range(count)];indeg=[0]*count
    for u,v in zip(src,dst):adj[u].append(v);indeg[v]+=1
    depth=[-1]*count;q=deque()
    for u in range(count):
        if indeg[u]==0:depth[u]=0;q.append(u)
    def traverse():
        while q:
            u=q.popleft()
            for v in adj[u]:
                if depth[v]<0:depth[v]=depth[u]+1;q.append(v)
    traverse();fallback=0
    for u in range(count):
        if depth[u]<0:depth[u]=0;q.append(u);fallback+=1;traverse()
    return depth,fallback

class GPENAdapter(torch.nn.Module):
    def __init__(self,p):
        super().__init__()
        self.net=archived().GPENOriginalSubgraphClassifier(num_features=27,max_tree_distance=512,edge_dim=1,
            hidden_dim=p['hidden'],pos_dim=16,num_layers=p['node_layers'],dropout=p['dropout'])
    def prepare(self,g,structural=None):
        raw=torch.cat([(g['values']*g['observed']).flatten(1),g['observed'].flatten(1),g['context']],1)
        if structural is None:
            depth,fallback=directed_depth(g['edges'],len(raw))
            if max(depth,default=0)>512:raise ValueError('Depth exceeds frozen positional range')
            td=torch.tensor(depth,dtype=torch.long,device=raw.device)
        else:td=structural['depth'];fallback=structural['fallback_roots']
        edge_attr=g['edge_length'].reshape(-1,1).to(raw)
        assert edge_attr.shape[0]==g['edges'].shape[1]
        assert torch.isfinite(raw).all() and torch.isfinite(edge_attr).all()
        return dict(raw=raw,edges=g['edges'],edge_attr=edge_attr,depth=td,subgraphs=g['candidates'],fallback_roots=fallback)
    def forward(self,x):
        return {'logits':self.net(x['raw'],x['edges'],x['edge_attr'],x['depth'],x['subgraphs'])}


def build_model(kind,p):
    if kind=='gpen':return GPENAdapter(p)
    if kind=='wlks':
        from .wlks import OfficialWLKS
        return OfficialWLKS(p)
    if kind=='subgnn':
        from .subgnn import OfficialSubGNN
        return OfficialSubGNN(p)
    from .neural import OfficialMLP,AuthorGCN,OfficialGPS,OfficialGLASS
    return {'mlp':OfficialMLP,'gcn':AuthorGCN,'graphgps':OfficialGPS,'glass':OfficialGLASS}[kind](p)
