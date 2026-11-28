"""Candidate membership encoding and propagation used by HydroTPC."""
import torch
from torch import nn
from torch.nn import functional as F

def snapshot_structure(g):
    n=len(g['values']);w=int(g['physical_width']);b=n//w;dev=g['values'].device
    assert n%w==0
    adj=torch.zeros((b,w,w),device=dev)
    src,dst=g['edges'];assert torch.equal(src//w,dst//w),'Cross-snapshot edge'
    adj[src//w,dst%w,src%w]=1.
    sym=(adj+adj.transpose(1,2)).clamp_max(1)
    eye=torch.eye(w,device=dev)[None]
    local=adj+eye;local=local/local.sum(-1,keepdim=True).clamp_min(1)
    walk=sym/sym.sum(-1,keepdim=True).clamp_min(1)
    power=walk;rw=[]
    for _ in range(8):rw.append(power.diagonal(dim1=1,dim2=2));power=power@walk
    rw=torch.stack(rw,-1)
    ids=g['candidates'];valid=ids>=0
    assert valid.any(1).all(),'Empty candidate'
    first=ids.masked_fill(~valid,n).amin(1);snap=first//w
    assert (((ids.clamp_min(0)//w)==snap[:,None])|~valid).all(),'Cross-snapshot candidate'
    member=torch.zeros((len(ids),w),device=dev)
    rr=torch.arange(len(ids),device=dev)[:,None].expand_as(ids)
    member[rr[valid],ids[valid]%w]=1
    blocks=[]
    # S2N-style normalized membership coarsening on real edges; no labels.
    for s in torch.unique(snap,sorted=True).tolist():
        ci=torch.where(snap==s)[0];m=member[ci];m=m/m.sum(1,keepdim=True).clamp_min(1)
        a=m@sym[s]@m.T
        a=a+torch.eye(len(ci),device=dev)
        a=a/a.sum(1,keepdim=True).clamp_min(1e-12)
        blocks.append((ci,a))
    return dict(width=w,snapshots=b,adj=adj,local=local,rw=rw,snap=snap,member=member,blocks=blocks)

def raw_features(g):
    return torch.cat([(g['values']*g['observed']).flatten(1),g['observed'].flatten(1),g['context']],1)

def pool(h,member):
    valid=member.bool();den=member.sum(1,keepdim=True).clamp_min(1)
    mean=(h*member[:,:,None]).sum(1)/den
    mx=h.masked_fill(~valid[:,:,None],-torch.inf).amax(1)
    return torch.cat([mean,mx],-1)

class LabelLayer(nn.Module):
    def __init__(self,h,drop):
        super().__init__();self.inside=nn.Linear(h,h);self.outside=nn.Linear(h,h);self.update=nn.Linear(h,h);self.norm=nn.LayerNorm(h);self.drop=nn.Dropout(drop)
    def forward(self,h,member,adj):
        mark=member[:,:,None]
        tagged=mark*self.inside(h)+(1-mark)*self.outside(h)
        return self.norm(h+self.drop(F.relu(self.update(torch.bmm(adj,tagged)))))

class LabelS2NAdapt(nn.Module):
    def __init__(self,kind,p):
        super().__init__();self.kind=kind;h=p['hidden'];drop=p['dropout'];self.input=nn.Linear(27,h)
        self.label=nn.Embedding(2,h) if kind in ('glass','glass_s2n') else None
        self.label_layers=nn.ModuleList([LabelLayer(h,drop) for _ in range(p['node_layers'])] if kind in ('glass','glass_s2n') else [])
        self.node_layers=nn.ModuleList([nn.Linear(h,h) for _ in range(p['node_layers'])] if kind=='s2n' else [])
        self.project=nn.Linear(2*h,h)
        self.candidate_layers=nn.ModuleList([nn.Linear(h,h) for _ in range(p['candidate_layers'])] if kind in ('s2n','glass_s2n') else [])
        self.norms=nn.ModuleList([nn.LayerNorm(h) for _ in range(p['candidate_layers'])] if kind in ('s2n','glass_s2n') else []);self.drop=nn.Dropout(drop)
        self.head=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Dropout(drop),nn.Linear(h,1))
    def prepare(self,g,structural=None):
        s=snapshot_structure(g) if structural is None else structural['structure']
        return dict(structure=s,raw=raw_features(g))
    def forward(self,x):
        s=x['structure'];base=F.relu(self.input(x['raw'])).reshape(s['snapshots'],s['width'],-1)
        if self.kind in ('glass','glass_s2n'):
            h=base[s['snap']]+self.label(s['member'].long())
            for layer in self.label_layers:h=layer(h,s['member'],s['local'][s['snap']])
        else:
            h=base
            for layer in self.node_layers:h=F.relu(layer(torch.bmm(s['local'],h)))
            h=h[s['snap']]
        c=F.relu(self.project(pool(h,s['member'])))
        if self.kind in ('s2n','glass_s2n'):
            for layer,norm in zip(self.candidate_layers,self.norms):
                out=torch.zeros_like(c)
                for ids,adj in s['blocks']:out[ids]=adj@c[ids]
                c=norm(c+self.drop(F.relu(layer(out))))
        return {'logits':self.head(c).squeeze(-1)}
