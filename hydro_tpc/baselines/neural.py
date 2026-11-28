"""Author model cores, with explicit continuous-feature/subgraph interfaces."""
import functools
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GraphNorm, GraphSizeNorm, GCNConv
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool
from .loader import definitions, function_namespace
from .data import SnapshotAdapter, pool

@functools.lru_cache(None)
def glass_source():
    env = function_namespace()
    # Official pad2batch, not an independently rewritten pooling function.
    utils = definitions('glass/impl/utils.py', ['pad2batch'], env)
    env.update(GCNConv=GCNConv, GraphNorm=GraphNorm, GraphSizeNorm=GraphSizeNorm,
               global_mean_pool=global_mean_pool, global_add_pool=global_add_pool,
               global_max_pool=global_max_pool, pad2batch=utils.pad2batch)
    return definitions('glass/impl/models.py',
        ['Seq', 'MLP', 'buildAdj', 'GLASSConv', 'EmbZGConv', 'PoolModule',
         'MeanPool', 'GLASS'], env)

class OfficialMLP(SnapshotAdapter):
    def __init__(self, p):
        super().__init__()
        self.net = glass_source().MLP(54, p['hidden'], 1, 2, dropout=p['dropout'])
    def one_snapshot(self, raw, item):
        return self.net(pool(raw, self.device_item(item,raw.device)['members'])).squeeze(-1)

class AuthorGCN(SnapshotAdapter):
    def __init__(self, p):
        super().__init__()
        mod = definitions('gcn/pygcn/layers.py', ['GraphConvolution'],
                          dict(torch=torch, math=__import__('math'),
                               Module=nn.Module, Parameter=nn.Parameter))
        h = p['hidden']; self.drop = p['dropout']
        self.layers = nn.ModuleList([mod.GraphConvolution(27 if i == 0 else h, h)
                                     for i in range(p['node_layers'])])
        self.head = glass_source().MLP(2*h, h, 1, 2, dropout=self.drop)
    def one_snapshot(self, raw, item):
        dev = raw.device; key = (item['key'], str(dev))
        if key not in self.topology_cache:
            a = torch.eye(item['width'], device=dev)
            e = self.device_item(item,dev)['edges']; a[e[0], e[1]] = 1
            # Symmetric normalisation of the author's undirected GCN operator.
            d = a.sum(1).clamp_min(1).rsqrt(); a = d[:, None]*a*d[None, :]
            self.topology_cache[key] = a.to_sparse().coalesce()
        h = raw
        for layer in self.layers: h = F.dropout(F.relu(layer(h, self.topology_cache[key])), self.drop, self.training)
        return self.head(pool(h, self.device_item(item,dev)['members'])).squeeze(-1)

@functools.lru_cache(None)
def gps_source():
    import numpy as np
    from types import SimpleNamespace
    import torch_geometric.nn as pygnn
    from torch_geometric.utils import to_dense_batch, degree, to_dense_adj, scatter
    from torch_geometric.utils.num_nodes import maybe_num_nodes
    # The pinned GPSLayer accesses only register.act_dict['relu'].
    # Supplying that same activation avoids importing optional GraphGym/Lightning.
    register = SimpleNamespace(act_dict={'relu': nn.ReLU})
    env = function_namespace()
    env.update(np=np, pygnn=pygnn, register=register,
               Linear_pyg=pygnn.Linear, to_dense_batch=to_dense_batch)
    layer = definitions('graphgps/graphgps/layer/gps_layer.py', ['GPSLayer'], env)
    stats = definitions('graphgps/graphgps/transform/posenc_stats.py',
                        ['get_rw_landing_probs'], dict(torch=torch, F=F,
                         to_dense_adj=to_dense_adj, degree=degree,scatter=scatter,
                         maybe_num_nodes=maybe_num_nodes))
    return layer, stats

class OfficialGPS(SnapshotAdapter):
    def __init__(self, p):
        super().__init__(); mod, _ = gps_source(); h = p['hidden']
        self.input = nn.Linear(27, h); self.pe = nn.Linear(8, h)
        self.edge = nn.Linear(1, h)
        self.layers = nn.ModuleList([mod.GPSLayer(h, 'GINE', 'Transformer', 4,
            dropout=p['dropout'], attn_dropout=p['dropout'],
            layer_norm=True, batch_norm=False) for _ in range(p['node_layers'])])
        self.head = glass_source().MLP(2*h, h, 1, 2, dropout=p['dropout'])
    def one_snapshot(self, raw, item):
        dev = raw.device;geometry=self.device_item(item,dev);edges = geometry['edges'];key=(item['key'], str(dev))
        if key not in self.topology_cache:
            self.topology_cache[key] = gps_source()[1].get_rw_landing_probs(
                list(range(1,9)), edges, num_nodes=item['width'])
        x = self.input(raw)+self.pe(self.topology_cache[key])
        # Unit edge attribute: graph topology only, no Hydro-specific edge processing.
        if 'batch' not in geometry:
            geometry['batch']=torch.zeros(len(x), dtype=torch.long, device=dev)
            geometry['unit_edges']=raw.new_ones((edges.shape[1],1))
        batch=Data(x=x, edge_index=edges, batch=geometry['batch'],
                   edge_attr=self.edge(geometry['unit_edges']))
        for layer in self.layers: batch=layer(batch)
        return self.head(pool(batch.x, geometry['members'])).squeeze(-1)

class BoundGraphNorm(nn.Module):
    """Apply the original PyG norm independently to replicated labeled graphs."""
    def __init__(self,norm):super().__init__();self.norm=norm;self.batch=None
    def forward(self,x):return self.norm(x,self.batch)

class OfficialGLASS(SnapshotAdapter):
    def __init__(self, p):
        super().__init__(); mod = glass_source(); h=p['hidden']
        conv=mod.EmbZGConv(h,h,p['node_layers'],max_deg=1,dropout=p['dropout'],
                          conv=mod.GLASSConv,gn=True,jk=False,aggr='mean',z_ratio=.8)
        # The only feature-interface replacement: categorical embedding -> Linear.
        # The author's normalisation, convolutions, labeling and pooling remain.
        conv.input_emb=nn.Linear(27,h)
        self.net=mod.GLASS(conv,nn.ModuleList([mod.MLP(h,h,1,2,dropout=p['dropout'])]),
                          nn.ModuleList([mod.MeanPool()]))
        self.microbatch=p.get('glass_candidate_batch',16)
        def bind(module):
            for name,child in list(module.named_children()):
                if isinstance(child,GraphNorm):setattr(module,name,BoundGraphNorm(child))
                else:bind(child)
        bind(self.net)
    def one_snapshot(self, raw, item):
        key=('glass',item['key'],str(raw.device),self.microbatch);zs=[];w=len(raw)
        if key not in self.device_cache:
            base=self.device_item(item,raw.device);edges=base['edges'];members=base['members']
            chunks=[];adj_by_size={}
            for start in range(0,len(members),self.microbatch):
                ids=members[start:start+self.microbatch].clone();b=len(ids)
                offset=torch.arange(b,device=raw.device)*w
                ids=torch.where(ids>=0,ids+offset[:,None],ids)
                edge=(edges[None,:,:]+offset[:,None,None]).permute(1,0,2).reshape(2,-1)
                mask=raw.new_zeros(b*w);mask[ids[ids>=0]]=1
                batch=torch.arange(b,device=raw.device).repeat_interleave(w)
                weights=raw.new_ones(edge.shape[1])
                if b not in adj_by_size:
                    adj_by_size[b]={a:glass_source().buildAdj(edge,weights,b*w,a)
                                     for a in {c.aggr for c in self.net.conv.convs}}
                chunks.append((b,ids,edge,mask,batch,weights,adj_by_size[b]))
            self.device_cache[key]=chunks
        # Batch size, operation order, trainable computations and dropout calls
        # are unchanged. Only label-free, non-differentiable geometry is cached.
        for b,ids,edge,mask,batch,weights,adjs in self.device_cache[key]:
            for norm in self.net.modules():
                if isinstance(norm,BoundGraphNorm):norm.batch=batch
            for conv in self.net.conv.convs:conv.adj=adjs[conv.aggr]
            zs.append(self.net(raw.repeat(b,1)[:,None,:],edge,weights,ids,mask).flatten())
        return torch.cat(zs)
