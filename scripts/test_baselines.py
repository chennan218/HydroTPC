"""Behavioral checks: independent candidate batching and timestamp isolation."""
import copy
import tempfile
from pathlib import Path
import numpy as np
import torch
from hydro_tpc import common
from .synthetic_fixture import make_npz
from hydro_tpc.data import load_source_graphs,training_view
from hydro_tpc.baselines.neural import OfficialGLASS,OfficialGPS,AuthorGCN,OfficialMLP
from hydro_tpc.baselines.subgnn import OfficialSubGNN
from hydro_tpc.baselines.wlks import OfficialWLKS

def main():
    common.seed(42);p=common.read(common.ROOT/'config/experiment.json');p.update(hidden=16,dropout=0.)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        for b in ('CN_PEARL_RIVER','CN_TAIHU_NETWORK','CN_YELLOW_RIVER','CN_YISHUSI_NETWORK'):
            make_npz(root/'data'/(b+'.npz'))
        graphs,_=load_source_graphs(root,'cpu',holdout='CN_HYBAS_4060667920');g=training_view(graphs[0],'station',.5,7)
        single=OfficialGLASS(dict(p,glass_candidate_batch=1)).eval()
        parallel=OfficialGLASS(dict(p,glass_candidate_batch=16)).eval()
        parallel.load_state_dict(single.state_dict())
        a=single(single.prepare(g))['logits'];b=parallel(parallel.prepare(g))['logits']
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        a.square().sum().backward();b.square().sum().backward()
        for x,y in zip(single.parameters(),parallel.parameters()):
            if x.grad is not None:torch.testing.assert_close(x.grad,y.grad,rtol=1e-4,atol=1e-5)
        for cls in (OfficialMLP,AuthorGCN,OfficialGPS,OfficialGLASS,OfficialSubGNN):
            model=cls(p).cpu().eval();x=model.prepare(g)
            with torch.no_grad():z=model(x)['logits']
            other=dict(g,labels=1-g['labels']);y=model.prepare(other)
            with torch.no_grad():torch.testing.assert_close(z,model(y)['logits'])
            altered=dict(x,raw=x['raw'].clone())
            altered['raw'][int(g['physical_width']):]+=100
            first=x['topology'][0]['indices']
            with torch.no_grad():torch.testing.assert_close(z[first],model(altered)['logits'][first])
        w=OfficialWLKS(p);x=w.prepare(g);w.choice=dict(k=1,depth=2)
        from sklearn.svm import LinearSVC
        w.svc=LinearSVC(dual=False,max_iter=20000).fit(w.matrix(x,w.choice,True),g['labels'].numpy())
        before=w(x)['logits'];saved=copy.deepcopy(w.state_dict())
        restored=OfficialWLKS(p);restored.load_state_dict(saved)
        torch.testing.assert_close(before,restored(restored.prepare(g))['logits'])
    print('AUTHOR_ADAPTER_BEHAVIOR_PASS; GLASS batching/gradients, label independence, timestamp isolation, WLKS reload')

if __name__=='__main__':main()
