"""HydroTPC feature imputation, candidate boundaries and directional propagation.
No checkpoint/output transfer, basin identifiers, class labels, or future snapshots
are used by forward. Not an official GLASS or S2N reproduction.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import LabelS2NAdapt, snapshot_structure, pool


def normalize(a):
    return a/a.sum(-1,keepdim=True).clamp_min(1e-12)

class HydroRebuild(LabelS2NAdapt):
    def __init__(self,kind,p,disabled=None):
        super().__init__('glass_s2n',p)
        self.disabled=disabled
        self.variant=kind;h=p['hidden'];drop=p['dropout']
        self.boundary=nn.Sequential(nn.Linear(6*h,h),nn.GELU(),nn.Dropout(drop),nn.Linear(h,h))
        self.direction=nn.ModuleList([nn.Linear(2*h,h) for _ in self.candidate_layers])
        # Initially retain the base feature stream; added modules learn jointly.
        nn.init.zeros_(self.boundary[-1].weight);nn.init.zeros_(self.boundary[-1].bias)
        for layer in self.direction:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        if kind=='hydro_rebuild_full':
            self.imputer=nn.Sequential(nn.Linear(27,h),nn.GELU(),nn.Linear(h,8))
            self.router=nn.Sequential(nn.Linear(24,h),nn.GELU(),nn.Linear(h,8))
            self.attribute=nn.Sequential(nn.Linear(27,h),nn.GELU(),nn.Dropout(drop),nn.Linear(h,h))
            self.attribute_gate=nn.Linear(2*h,h)
            self.attribute_out=nn.Linear(h,h)
            nn.init.zeros_(self.attribute_out.weight);nn.init.zeros_(self.attribute_out.bias)

    def prepare(self,g,structural=None):
        x=super().prepare(g,structural)
        s=x['structure']
        if structural is None:
            m=s['member'];adj=s['adj'][s['snap']]
            up=(torch.bmm(m[:,None,:],adj).squeeze(1)>0).float()*(1-m)
            down=(torch.bmm(m[:,None,:],adj.transpose(1,2)).squeeze(1)>0).float()*(1-m)
            blocks=[]
            for ids,_ in s['blocks']:
                mm=m[ids];mm=mm/mm.sum(1,keepdim=True).clamp_min(1)
                snap=int(s['snap'][ids[0]])
                a=mm@s['adj'][snap]@mm.T
                a=a+torch.eye(len(ids),device=a.device)
                blocks.append((ids,normalize(a),normalize(a.T)))
            x.update(upstream=up,downstream=down,directed_blocks=blocks)
        else:
            for key in ('upstream','downstream','directed_blocks'):x[key]=structural[key]
        x['values']=g['values'].flatten(1);x['observed']=g['observed'].flatten(1).to(x['raw'])
        return x

    def forward(self,x):
        s=x['structure'];raw=x['raw'];proposal=None;attribute=None
        if self.variant=='hydro_rebuild_full':
            values=x['values'];observed=x['observed'];w=s['width'];b=s['snapshots']
            # Local one-hop estimates never cross timestamps; all statistics are
            # per snapshot and feature, with no global future normalization.
            v=values.reshape(b,w,8);o=observed.reshape(b,w,8)
            adj=s['adj']+s['adj'].transpose(1,2)
            count=adj@o;neighbor=(adj@(v*o))/count.clamp_min(1)
            if self.disabled=='imputation':
                filled=values*observed
            else:
                proposal=self.imputer(raw)
                filled=values*observed+(1-observed)*(.5*proposal+.5*neighbor.reshape(-1,8))
            residual=(filled-neighbor.reshape(-1,8)).abs()*(count.reshape(-1,8)>0)
            support=count/count.amax(1,keepdim=True).clamp_min(1)
            route=torch.sigmoid(self.router(torch.cat([residual,observed,support.reshape(-1,8)],1)))
            graph_values=filled*(1-route)
            graph_raw=torch.cat([graph_values,observed,raw[:,16:]],1)
            attr_raw=torch.cat([filled*route,observed,raw[:,16:]],1)
            attribute=self.attribute(attr_raw).reshape(b,w,-1)
        else:graph_raw=raw
        base=F.relu(self.input(graph_raw)).reshape(s['snapshots'],s['width'],-1)
        h=base[s['snap']]+self.label(s['member'].long())
        for layer in self.label_layers:h=layer(h,s['member'],s['local'][s['snap']])
        inside=pool(h,s['member'])
        c=F.relu(self.project(inside))
        if self.disabled not in ('boundary', 'boundary_direction'):
            up=pool_safe(h,x['upstream']);down=pool_safe(h,x['downstream'])
            c=c+self.boundary(torch.cat([inside,up,down],1))
        if attribute is not None:
            a=F.relu(self.project(pool(attribute[s['snap']],s['member'])))
            gate=torch.sigmoid(self.attribute_gate(torch.cat([c,a],1)))
            c=c+self.attribute_out(gate*a)
        for layer,norm,direction in zip(self.candidate_layers,self.norms,self.direction):
            mixed=torch.zeros_like(c);upstream=torch.zeros_like(c);downstream=torch.zeros_like(c)
            for ids,adj in s['blocks']:mixed[ids]=adj@c[ids]
            update=F.relu(layer(mixed))
            if self.disabled not in ('direction', 'boundary_direction'):
                for ids,up,down in x['directed_blocks']:
                    upstream[ids]=up@c[ids];downstream[ids]=down@c[ids]
                update=update+direction(torch.cat([upstream,downstream],1))
            c=norm(c+self.drop(update))
        out={'logits':self.head(c).squeeze(-1)}
        if proposal is not None:out['reconstruction']=proposal
        return out

def pool_safe(h,member):
    # Empty upstream/downstream boundaries are valid; do not create -inf.
    den=member.sum(1,keepdim=True).clamp_min(1)
    mean=(h*member[:,:,None]).sum(1)/den
    mx=h.masked_fill(~member.bool()[:,:,None],-torch.inf).amax(1)
    mx=torch.where(member.any(1)[:,None],mx,torch.zeros_like(mx))
    return torch.cat([mean,mx],1)


