"""Author SubGNN: all three channels and both internal/border paths.

The experiment runner/Lightning is replaced with the common trainer. Author
samplers, DTW similarities, SG_MPN message/update and SubGNN forward are used.
"""
import ast
import functools
import hashlib
from collections import defaultdict
from types import SimpleNamespace
import random
import numpy as np
import networkx as nx
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.nn import MessagePassing
from upstream.fastdtw.fastdtw import fastdtw
from .loader import definitions,function_namespace,ROOT
from .data import SnapshotAdapter
from hydro_tpc.rng_guard import isolated_evaluation_rng

class FeatureLookup(nn.Module):
    def __init__(self):super().__init__();self.values=None
    def forward(self,ids):return self.values[ids]

@functools.lru_cache(None)
def sources():
    config=SimpleNamespace(PAD_VALUE=0)
    env=function_namespace();env.update(config=config,np=np,nx=nx,random=random,
        defaultdict=defaultdict,typing=__import__('typing'),fastdtw=fastdtw,
        pad_sequence=pad_sequence,MessagePassing=MessagePassing)
    utils_names=[]
    path=ROOT/'upstream/subgnn/SubGNN/subgraph_utils.py'
    for n in ast.parse(path.read_text()).body:
        if isinstance(n,ast.FunctionDef):utils_names.append(n.name)
    utils=definitions('subgnn/SubGNN/subgraph_utils.py',utils_names,env)
    # NumPy 2 / NetworkX 3 no longer return np.matrix here. Avoid its old
    # two-dimensional boolean indexing; this computes exactly the same border.
    def border_nodes(graph,subgraph):
        inside=set(subgraph.nodes());outside=set(graph.nodes())-inside
        border=[u for u in subgraph.nodes() if any(v in outside for v in graph[u])]
        return np.asarray(border,dtype=int),np.asarray(sorted(outside),dtype=int)
    utils.get_border_nodes=border_nodes
    env['subgraph_utils']=utils
    gamma=definitions('subgnn/SubGNN/gamma.py',
        ['get_degree_sequence','calc_dist','calc_dtw'],env)
    env['gamma']=gamma
    path=ROOT/'upstream/subgnn/SubGNN/anchor_patch_samplers.py'
    names=[n.name for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)]
    samplers=definitions('subgnn/SubGNN/anchor_patch_samplers.py',names,env)
    # Empty external boundary is valid (e.g. an anchor covers a whole component).
    walk=samplers.triangular_random_walk
    def safe_walk(h,g,sg,wl,border,valid,inside):
        if not inside and len(border)==0:return []
        return walk(h,g,sg,wl,border,valid,inside)
    samplers.triangular_random_walk=safe_walk
    mpn=definitions('subgnn/SubGNN/subgraph_mpn.py',['SG_MPN'],env)
    class ModernSGMPN(mpn.SG_MPN):
        def forward(self,networkx_graph,sims,cc_ids,cc_embeds,cc_embed_mask,
                    anchor_patches,anchor_embeds,anchor_mask,anchors_sim_index):
            # Newer Torch embedding/indexing can return non-contiguous tensors;
            # author code uses view(), so preserve values while making strides explicit.
            return super().forward(networkx_graph,sims.contiguous(),cc_ids.contiguous(),
                cc_embeds.contiguous(),cc_embed_mask.contiguous(),anchor_patches.contiguous(),
                anchor_embeds.contiguous(),anchor_mask.contiguous(),anchors_sim_index)
        # PyG removed the private __check_input__/__collect__ interfaces.
        # Execute the author's message and update, with the identical sum aggregate.
        def propagate(self,edge_index,size=None,**kw):
            x=kw['x'];msg=self.message(x[edge_index[0]],kw['similarity'])
            out=torch.zeros_like(x);out.index_add_(0,edge_index[1],msg)
            return self.update(out,x),msg
    env.update(SG_MPN=ModernSGMPN,pl=SimpleNamespace(LightningModule=nn.Module),
               **{k:getattr(samplers,k) for k in names})
    # Keep only the constructor and exact computational methods, not old I/O.
    path=ROOT/'upstream/subgnn/SubGNN/SubGNN.py';tree=ast.parse(path.read_text())
    selected=[]
    for node in tree.body:
        if isinstance(node,ast.ClassDef) and node.name=='LSTM':selected.append(node)
        if isinstance(node,ast.ClassDef) and node.name=='SubGNN':
            node.body=[x for x in node.body if isinstance(x,ast.FunctionDef) and x.name in
                       ('__init__','run_mpn_layer','forward','initialize_cc_embeddings','initialize_cc_ids')]
            selected.append(node)
    ns=dict(env);exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),ns)
    Parent=ns['SubGNN']
    class Core(Parent):
        def read_data(self):
            self.num_classes=1;self.multilabel=False;self.node_embeddings=FeatureLookup()
    return Core,samplers,gamma

class OfficialSubGNN(SnapshotAdapter):
    def __init__(self,p):
        super().__init__();Core,_,_=sources();h=p['hidden']
        self.hp=dict(node_embed_size=h,n_layers=p['node_layers'],
            use_neighborhood=True,use_position=True,use_structure=True,
            n_anchor_patches_N_in=8,n_anchor_patches_N_out=8,
            n_anchor_patches_pos_in=8,n_anchor_patches_pos_out=8,n_anchor_patches_structure=8,
            linear_hidden_dim_1=h,linear_hidden_dim_2=h,lin_dropout=p['dropout'],
            lstm_dropout=0.,lstm_n_layers=1,lstm_aggregator='last',trainable_cc=False,
            cc_aggregator='sum',use_mpn_projection=True,norm_pos_struc_embed=True,
            structure_similarity_fn='dtw',structure_patch_type='triangular_random_walk',
            sample_walk_len=4,random_walk_len=4,n_triangular_walks=3,rw_beta=.5,
            max_sim_epochs=1,structure_anchor_patch_radius=1,batch_norm=False,ff_attn=False)
        self.core=Core(self.hp,'','','','','','','')
        self.input=nn.Linear(27,h)

    def topology(self,item):
        key=item['key']
        if key in self.topology_cache:return self.topology_cache[key]
        _,sam,gamma=sources();hp=self.hp
        graph=nx.Graph();graph.add_nodes_from(range(1,item['width']+1))
        graph.add_edges_from((int(u)+1,int(v)+1) for u,v in item['edges'].T)
        self.core.networkx_graph=graph
        with isolated_evaluation_rng(int(key[:8],16)%2000000000):
            ids=[(row[row>=0]+1).tolist() for row in item['members']]
            cc=self.core.initialize_cc_ids(ids)
            border=torch.zeros((*cc.shape[:2],item['width']),dtype=torch.long)
            np_sim=torch.zeros((*cc.shape[:2],item['width']))
            distances=dict(nx.all_pairs_shortest_path_length(graph))
            for i in range(len(cc)):
                for j in range(cc.shape[1]):
                    nodes=cc[i,j][cc[i,j]>0].tolist()
                    if not nodes:continue
                    neighbors=set()
                    for n in nodes:neighbors.update(graph[n])
                    outside=sorted(neighbors-set(nodes));border[i,j,:len(outside)]=torch.tensor(outside)
                    np_sim[i,j]=torch.tensor([min(distances[u].get(v,item['width']+1) for u in nodes)
                                              for v in range(1,item['width']+1)])
            ni,nb=sam.init_anchors_neighborhood('test',hp,graph,'cpu',None,None,cc,None,None,border)
            # Position anchors are sampled from all nodes of each target subgraph.
            pi={ 'test':{l:torch.tensor([sam.sample_position_anchor_patches(hp,graph,row) for row in ids])
                          for l in range(hp['n_layers'])}}
            pe=sam.init_anchors_pos_ext(hp,graph,'cpu')
            anchors=sam.sample_structure_anchor_patches(hp,graph,'cpu',hp['max_sim_epochs'])
            irw=sam.perform_random_walks(hp,graph,anchors,True)
            brw=sam.perform_random_walks(hp,graph,anchors,False)
            sa=sam.init_anchors_structure(hp,anchors,irw,brw)
            sims=[]
            for inside in (True,False):
                adeg=[gamma.get_degree_sequence(graph,a,internal=inside) for a in anchors]
                # Repeated candidate structures use one DTW result per degree sequence.
                memo={};values=[]
                for c in cc.reshape(-1,cc.shape[-1]):
                    seq=tuple(gamma.get_degree_sequence(graph,c,internal=inside))
                    if seq not in memo:memo[seq]=[gamma.calc_dtw(list(seq),a) if seq and len(a) else 0. for a in adeg]
                    values.append(memo[seq])
                a=torch.tensor(values,dtype=torch.float32).reshape(*cc.shape[:2],len(anchors))
                a[cc[:,:,0]==0]=0;sims.append(a)
        result=dict(graph=graph,cc=cc,ids=ids,np=np_sim,si=sims[0],sb=sims[1],ni=ni,nb=nb,pi=pi,pe=pe,sa=sa)
        self.topology_cache[key]=result;return result

    def one_snapshot(self,raw,item):
        t=self.topology(item);dev=raw.device;core=self.core
        if core.device!=dev:
            core.device=dev
            for module in core.modules():
                if hasattr(module,'device'):module.device=dev
        core.networkx_graph=t['graph']
        h=self.input(raw);core.node_embeddings.values=torch.cat([h.new_zeros((1,h.shape[1])),h])
        def move(x):
            if isinstance(x,torch.Tensor):return x.to(dev)
            if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
            if isinstance(x,tuple):return tuple(move(v) for v in x)
            return x
        key=('subgnn',item['key'],str(dev))
        if key not in self.device_cache:
            self.device_cache[key]={k:move(t[k]) for k in ('ni','nb','pi','pe','sa','cc','np','si','sb')}
            self.device_cache[key]['idx']=torch.arange(len(t['cc']),device=dev)[:,None]
        a=self.device_cache[key]
        core.anchors_neigh_int=a['ni'];core.anchors_neigh_border=a['nb']
        core.anchors_pos_int=a['pi'];core.anchors_pos_ext=a['pe'];core.anchors_structure=a['sa']
        cc=a['cc'];idx=a['idx']
        z=core('test',None,None,None,None,None,None,None,cc,idx,
               a['np'],a['si'],a['sb'])
        return z.squeeze(-1)
