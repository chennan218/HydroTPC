"""Same hard views; restore original structural-group weighting for hard BCE."""
import numpy as np
import torch
from torch.nn import functional as F
from .hard_stations import KINDS,REMOVALS,VARIANTS,station_mask
from .losses import weighted_bce

HARD_SHARE=.15
HARD_BOUNDARY_WEIGHT=.05
HARD_MARGIN=.5
HARD_WARMUP=20


def prepare_hard_views(model,graphs,clean):
    bank=[];audit={g['basin']:[] for g in graphs}
    for kind in KINDS:
        for removal in REMOVALS:
            for variant in VARIANTS:
                views=[]
                for g,c in zip(graphs,clean):
                    assert bool(g['train'].all()) and not bool(g['val'].any())
                    width=int(g['physical_width']);edges=g['edges'].detach().cpu().numpy()
                    first=(edges[0]<width)&(edges[1]<width)
                    keep,report=station_mask(width,g['physical_station_slots'],edges[:,first],
                        g['candidates'].detach().cpu().numpy(),kind,removal,variant)
                    mask=torch.as_tensor(np.tile(keep,len(g['values'])//width),device=g['values'].device)
                    changed=dict(g,values=g['values']*mask[:,None,None],observed=g['observed']*mask[:,None,None])
                    assert not bool(changed['observed'][~g['training_nodes']].any())
                    assert torch.equal(changed['context'],g['context'])
                    views.append(model.prepare(changed,c));audit[g['basin']].append(report)
                bank.append(views)
    return bank,audit


def hard_bce(logits,g):
    return weighted_bce(logits,g)


def boundary_stability(hard,clean,g):
    # Labels are source TRAIN labels. No threshold or target label is fitted.
    sign=2*g['labels'].to(hard)-1
    violation=F.relu(sign*(clean.detach()-hard)-HARD_MARGIN)
    weights=g['weights'].to(hard);weights=weights/weights.sum().clamp_min(1e-12)
    return (F.smooth_l1_loss(violation,torch.zeros_like(violation),reduction='none')*weights).sum()


def selftest():
    g=dict(labels=torch.tensor([1.,0.,0.,0.]),weights=torch.tensor([1.,2.,3.,4.]))
    z=torch.tensor([-.7,.2,1.1,-1.3],requires_grad=True)
    loss=hard_bce(z,g)
    expected=(-g['labels']*F.logsigmoid(z)-(1-g['labels'])*F.logsigmoid(-z))
    assert torch.allclose(loss,(expected*g['weights']/g['weights'].sum()).sum())
    loss.backward()
    assert torch.allclose(z.grad,(z.detach().sigmoid()-g['labels'])*g['weights']/g['weights'].sum())
    zero=torch.zeros(4,requires_grad=True);hard_bce(zero,g).backward()
    assert torch.allclose(zero.grad[0].abs()/zero.grad.abs().sum(),torch.tensor(.1))
    clean=torch.tensor([2.,-2.,-2.,-2.],requires_grad=True)
    good=torch.tensor([2.2,-2.2,-2.2,-2.2],requires_grad=True)
    assert boundary_stability(good,clean,g)==0
    bad=torch.tensor([0.,0.,0.,0.],requires_grad=True)
    loss=boundary_stability(bad,clean,g);assert float(loss)>0
    loss.backward();assert clean.grad is None and bool(torch.isfinite(bad.grad).all())
    assert bad.grad[0]<0 and bool((bad.grad[1:]>0).all())
    print('HARD_STATION_ORIGINAL_GROUP_WEIGHT_BOUNDARY_GRADIENT_PASS',flush=True)


if __name__=='__main__':selftest()
