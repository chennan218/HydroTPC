"""Write all target predictions without opening target labels or weights."""
import statistics
import numpy as np
import torch
from . import common
from .data import validation_view
from .target import load_features
from .models import build
from .estimator_identity import prediction_estimator


@torch.no_grad()
def run(root,name,seed,device):
    cfg=common.read(root/'RUN.json')
    if cfg['protocol']!='four_source_external':raise ValueError('Wrong protocol')
    target=cfg['holdout'];folder=root/name/('seed%d'%seed)
    checkpoint=folder/'selected.pt';trained=common.read(folder/'COMPLETE.json')
    key=name+'/'+str(seed)
    if common.sha(checkpoint)!=common.read(root/'SELECTION_RECORD.json')[key]:raise ValueError('Selection changed')
    destination=folder/'TARGET_PREDICTIONS.npz';record=folder/'PREDICTED.json'
    if record.exists():
        old=common.read(record)
        if common.sha(destination)!=old['prediction_sha256'] or old['checkpoint_sha256']!=common.sha(checkpoint):raise ValueError('Existing predictions changed')
        print('SKIP_PREDICTED',name,seed,flush=True);return
    audit=trained['source_audit']
    if audit['holdout_not_opened']!=target or set(audit['source_basins'])!=set(cfg['source_basins']) or len(audit['source_basins'])!=4:
        raise ValueError('Source training did not exclude target or lacked a source')
    path=common.ROOT/'data'/(target+'.npz')
    if common.sha(path)!=cfg['data_sha256']['data/'+target+'.npz']:raise ValueError('Target NPZ changed')
    # load_features deliberately excludes the labels/weights arrays.
    graph=load_features(path,target,audit['center'],audit['scale'],device)
    if 'labels' in graph or 'weights' in graph or bool(graph['train'].any()) or bool(graph['background_normal'].any()):
        raise ValueError('Target supervision reached inference')
    saved=common.load(checkpoint,device)
    model=build(name,cfg['config']).to(device)
    model.load_state_dict(saved['model']);model.eval()
    p=cfg['config']
    cases=[('clean',0,0)]+[('station',r,s) for r in p['selection_removals'] for s in p['reserved_mask_seeds']]
    if len(cases)!=5:raise ValueError('Expected clean and four station-masked cases')
    bank={}
    for row in trained['profile']['rows']:
        if row['basin']==target:raise ValueError('Target threshold leakage')
        bank.setdefault((row['mode'],row['removal']),[]).append(row['threshold_logit'])
    logits=[];thresholds=[];ids=None
    for mode,removal,mask_seed in cases:
        view=validation_view(graph,'station',removal,mask_seed)
        v=model(model.prepare(view))['logits'].detach().cpu().numpy().astype(np.float64)
        if ids is None:ids=np.asarray(view['candidate_ids'],dtype=str)
        if len(v)!=len(ids) or not np.isfinite(v).all() or not np.array_equal(ids,view['candidate_ids']):
            raise ValueError('Target candidate order or logits changed across cases')
        values=bank[(mode,removal)]
        expected=4*(1 if mode=='clean' else len(p['selection_mask_seeds']))
        if len(values)!=expected:raise ValueError('Wrong source-only threshold count')
        thresholds.append(float(statistics.median(values)))
        logits.append(v)
    # Commit a label-free prediction file before any score is computed.
    tmp=destination.with_name(destination.name+'.tmp')
    with tmp.open('wb') as output:
        np.savez_compressed(output,candidate_ids=ids,logits=np.stack(logits),
            thresholds=np.asarray(thresholds),modes=np.asarray([x[0] for x in cases]),
            removals=np.asarray([x[1] for x in cases]),mask_seeds=np.asarray([x[2] for x in cases]))
    tmp.replace(destination)
    common.write(record,dict(model=name,seed=seed,target=target,
        continuous_score_estimator=prediction_estimator(name),
        prediction_sha256=common.sha(destination),checkpoint_sha256=common.sha(checkpoint),
        target_sha256=common.sha(path),candidate_count=len(ids),case_count=len(cases),
        target_labels_read=False,target_weights_read=False,
        threshold='source-only pooled median of four basins; never target-refitted'))
    print('PREDICTED_LABEL_FREE',target,name,seed,len(ids),flush=True)
