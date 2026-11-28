from pathlib import Path
import numpy as np

def make_npz(path,year=None):
    width=5;dates=([f'{year}-03-01',f'{year}-04-01'] if year else
                  ['2012-03-01','2013-03-01','2014-03-01','2015-03-01','2015-04-01'])
    n=width*len(dates);rng=np.random.default_rng(7)
    node_dates=np.repeat(np.asarray(dates),width);node_year=np.asarray([int(s[:4]) for s in node_dates])
    edges=np.asarray([(s*width+u,s*width+v) for s in range(len(dates)) for u,v in ((0,1),(1,2),(2,3),(1,4))]).T
    candidates=np.asarray([[s*width+u for u in nodes] for s in range(len(dates)) for nodes in ((0,1,2),(2,3,4))])
    candidate_dates=np.repeat(dates,2);candidate_year=np.asarray([int(s[:4]) for s in candidate_dates])
    context=np.zeros((n,11),np.float32);context[:,7]=1
    context[:,2:7]=np.tile(np.arange(width*5).reshape(width,5)/100,(len(dates),1))
    values=rng.normal(size=(n,2,4)).astype(np.float32);observed=np.ones_like(values)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,values=values,observed=observed,context=context,edges=edges,
       edge_length=np.full(edges.shape[1],.1,np.float32),evidence_edges=edges,evidence_length=np.ones(edges.shape[1],np.float32),
       candidates=candidates,labels=np.tile([0,1],len(dates)).astype(np.float32),weights=np.ones(len(candidates),np.float32),
       node_dates=node_dates,node_year=node_year,candidate_year=candidate_year,candidate_dates=candidate_dates,
       candidate_ids=np.asarray(['id%d'%i for i in range(len(candidates))]),groups=np.asarray(['group%d'%i for i in range(len(candidates))]))
