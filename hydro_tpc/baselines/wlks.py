"""WLKS author WL4S / KHopSubgraph / continuous attribute core + LinearSVC.

Use explicit sparse histograms and the author's supported linear classifier
instead of an O(number_of_candidates**2) dense kernel. Hyperparameters are
selected only on source development masks.
"""
import functools
import copy
import statistics
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch_geometric.data import Data,Batch
from torch_geometric.nn import WLConv,global_add_pool
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import k_hop_subgraph
from torch_scatter import scatter_add
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
import warnings
from .loader import definitions,function_namespace
from .data import snapshots,raw_features

@functools.lru_cache(None)
def source():
    env=function_namespace();env.update(MessagePassing=MessagePassing,scatter_add=scatter_add,Identity=nn.Identity)
    cont=definitions('wlks/WLKS/wl_utils.py',['MyIdentity','WLConvContinuous'],env)
    env.update(WLConv=WLConv,WLConvContinuous=cont.WLConvContinuous,MyIdentity=cont.MyIdentity,
               global_add_pool=global_add_pool,tqdm=lambda x,**kw:x)
    wl=definitions('wlks/WLKS/wl4s.py',['WL4S'],env)
    env.update(BaseTransform=BaseTransform,Data=Data,k_hop_subgraph=k_hop_subgraph)
    kh=definitions('wlks/WLKS/data_transform.py',['KHopSubgraph'],env)
    return wl,kh

def resize(a,width):
    a=sp.csr_matrix(a)
    if a.shape[1]>=width:return a[:,:width]
    return sp.hstack([a,sp.csr_matrix((a.shape[0],width-a.shape[1]))],format='csr')

class OfficialWLKS(nn.Module):
    def __init__(self,p):
        super().__init__();self.p=p;wl,_=source()
        self.depth=max(p.get('wlks_depths',[2,3]))
        self.ks=p.get('wlks_k',[0,1,2])
        self.wls={k:wl.WL4S('water','separated',self.depth,True,k_to_sample=k) for k in self.ks}
        self.connected=wl.WL4S('water','connected',self.depth,True)
        self.continuous=wl.WL4S('water','connected',self.depth,True,layer_name='WLConvContinuous')
        self.svc=None;self.choice=None;self.widths=None;self.geometry={}

    def get_extra_state(self):
        return dict(svc=self.svc,choice=self.choice,widths=self.widths,
                    maps={str(k):[dict(c.hashmap) for c in w.convs] for k,w in self.wls.items()},
                    connected=[dict(c.hashmap) for c in self.connected.convs])

    def set_extra_state(self,state):
        self.svc=state['svc'];self.choice=state['choice'];self.widths=state['widths']
        for k,w in self.wls.items():
            for conv,m in zip(w.convs,state['maps'][str(k)]):conv.hashmap=m
        for conv,m in zip(self.connected.convs,state['connected']):conv.hashmap=m

    @torch.no_grad()
    def one_snapshot(self,raw,item):
        key=item['key'];members=item['members'];width=item['width'];edges=item['edges']
        rr=torch.arange(len(members))[:,None].expand_as(members);valid=members>=0
        positions=members[valid];batches=rr[valid]
        if key not in self.geometry:
            conn=self.connected(torch.ones((width,1),dtype=torch.long),edges,batches,positions)
            sub=[]
            for k in self.ks:
                trans=source()[1].KHopSubgraph(edges,k,True,width)
                all_data=Batch.from_data_list([trans(Data(x=m[m>=0,None])) for m in members])
                hs=self.wls[k](torch.ones((len(all_data.x),1),dtype=torch.long),
                               all_data.edge_index,all_data.batch,mask=all_data.mask)
                sub.append([sp.csr_matrix(a.numpy()) for a in hs])
            self.geometry[key]=([sp.csr_matrix(a.numpy()) for a in conn],sub)
        conn,sub=self.geometry[key]
        attrs=self.continuous(raw,edges,batches,positions)
        attrs=[sp.csr_matrix(torch.nan_to_num(a).numpy()) for a in attrs]
        return conn,sub,attrs

    def prepare(self,g,structural=None):
        raw=raw_features(g).detach().cpu();parts=[]
        for item in snapshots(g):
            s=item['stamp'];w=item['width'];parts.append((item,self.one_snapshot(raw[s*w:(s+1)*w],item)))
        # Keep feature blocks separate until the train vocabulary size is known.
        result={}
        for ki,k in enumerate(self.ks):
            for depth in range(self.depth):
                blocks=[]
                for bi in range(3):
                    arrays=[values[0][depth] if bi==0 else values[1][ki][depth] if bi==1 else values[2][depth]
                            for _,values in parts]
                    width=max(a.shape[1] for a in arrays)
                    a=sp.vstack([resize(a,width) for a in arrays],format='csr')
                    order=np.concatenate([item['indices'].numpy() for item,_ in parts])
                    blocks.append(a[np.argsort(order)])
                result[(k,depth+1)]=blocks
        return dict(features=result,device=g['values'].device)

    def matrix(self,x,choice,fit=False):
        blocks=x['features'][(choice['k'],choice['depth'])]
        if fit:self.widths=[a.shape[1] for a in blocks]
        # Same mixed-kernel construction as the author's attribute extension.
        scales=np.sqrt(self.p.get('wlks_kernel_weights',[.45,.45,.10]))
        return sp.hstack([resize(a,w)*s for a,w,s in zip(blocks,self.widths,scales)],format='csr')

    def forward(self,x):
        if self.svc is None:raise RuntimeError('WLKS must be fitted before prediction')
        z=self.svc.decision_function(self.matrix(x,self.choice))
        return dict(logits=torch.as_tensor(z,dtype=torch.float32,device=x['device']))

def run(root,name,seed,dev):
    from .. import common
    from hydro_tpc.data import load_source_graphs,training_view
    from ..train import validation,profile
    cfg=common.read(root/'RUN.json');p=cfg['config'];out=root/name/('seed%d'%seed);out.mkdir(parents=True,exist_ok=True)
    # WLKS is a kernel/SVM grid search, not a 200-step gradient model.
    grid_size=len(p.get('wlks_k',[0,1,2]))*len(p.get('wlks_depths',[2,3]))*len(p.get('wlks_C',[.1,1.,10.]))
    ident=dict(name=name,seed=seed,search_budget=grid_size,svm_max_iter=20000,
               data_sha256=cfg['data_sha256'],holdout=cfg['holdout'])
    if (out/'COMPLETE.json').exists():
        old=common.read(out/'COMPLETE.json')
        if old['identity']!=ident or common.sha(out/'selected.pt')!=old['checkpoint_sha256']:raise ValueError('WLKS saved task differs')
        print('SKIP_COMPLETE',name,seed,flush=True);return
    if cfg.get('protocol')!='four_source_external':raise ValueError('Use main.py with the frozen external protocol')
    common.seed(seed);started=time.time();graphs,audit=load_source_graphs(__import__('pathlib').Path(cfg['data_project']),dev,holdout=cfg['holdout'])
    if len(graphs)!=4 or set(audit['source_basins'])!=set(cfg['source_basins']) or cfg['holdout'] in audit['source_basins']:
        raise ValueError('External WLKS must contain exactly four non-target basins')
    audit['holdout_not_opened']=cfg['holdout'];audit['source_selector']='four frozen HydroTPC source graphs'
    model=OfficialWLKS(p)
    # Match the neural methods' source clean and station augmentation distribution.
    train_views=[training_view(g,'station',0,p['training_mask_seeds'][0]) for g in graphs]
    if cfg['stage']!='smoke':
        for ms in p['training_mask_seeds']:
            for r in p['training_removals']:
                for mode in ('station','station_indicator'):
                    train_views.extend(training_view(g,mode,r,ms) for g in graphs)
    inputs=[];ys=[];weights=[]
    for i,g in enumerate(train_views):
        inputs.append(model.prepare(g));ys.append(g['labels'].cpu().numpy());weights.append(g['weights'].cpu().numpy())
        common.write(out/'STATUS.json',dict(phase='wlks_features',completed=i+1,total=len(train_views)))
    bank=validation(model,graphs,p)
    Cs=[1.] if cfg['stage']=='smoke' else p.get('wlks_C',[.1,1.,10.])
    choices=[dict(k=k,depth=d,C=c) for k in model.ks for d in p.get('wlks_depths',[2,3]) for c in Cs]
    if cfg['stage']=='smoke':choices=choices[:1]
    history=[];best=None
    # Resumability: completed configurations are persisted, no half-fitted estimator is reused.
    saved=out/'search.pt'
    if saved.exists():
        state=common.load(saved,'cpu')
        if state['identity']!=ident:raise ValueError('WLKS search identity differs')
        history=state['history'];best=state['best']
    for i,ch in enumerate(choices):
        if i<len(history):continue
        blocks=[a['features'][(ch['k'],ch['depth'])] for a in inputs]
        model.widths=[max(block[j].shape[1] for block in blocks) for j in range(3)]
        matrix=sp.vstack([model.matrix(a,ch) for a in inputs],format='csr')
        model.choice=ch;model.svc=LinearSVC(C=ch['C'],dual=False,max_iter=20000,random_state=seed,tol=1e-5)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            model.svc.fit(matrix,np.concatenate(ys),sample_weight=np.concatenate(weights))
        pr=profile(model,bank,p);row=dict(step=i+1,config=ch,profile=pr);history.append(row)
        if best is None or tuple(pr['score'])>tuple(best['profile']['score']):
            best=dict(step=i+1,profile=pr,model=copy.deepcopy(model.state_dict()))
        common.save(saved,dict(identity=ident,history=history,best=best))
        common.write(out/'STATUS.json',row)
        print('WLKS_SEARCH',seed,i+1,'/',len(choices),ch,'F1',pr['macro_f1'],'AP',pr['ap'],flush=True)
    common.save(out/'selected.pt',dict(identity=ident,model=best['model'],profile=best['profile'],selected_step=best['step'],audit=audit))
    common.write(out/'HISTORY.json',dict(history=history))
    common.write(out/'COMPLETE.json',dict(identity=ident,selected_step=best['step'],checkpoint_sha256=common.sha(out/'selected.pt'),
                 profile=best['profile'],source_audit=audit,seconds=time.time()-started,
                 fit_method='author WLKS mixed explicit histograms + supported LinearSVC; source-only selection'))
