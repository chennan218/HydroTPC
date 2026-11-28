"""Lock all label-free predictions, then score a single frozen target once."""
from __future__ import annotations

import statistics

import numpy as np
from sklearn.metrics import f1_score, average_precision_score

from . import common
from .ablations import compare
from .archive import check_archive
from .boundary_comparison import compare_boundary_components
from .calibration import calibrated_threshold, coverage_calibration_lock
from .scale_comparison import compare_scale_training
from .estimator_identity import core_report_contract


def prediction_lock(root):
    cfg=common.read(root/'RUN.json')
    target=cfg['holdout'];path=common.ROOT/'data'/(target+'.npz')
    if common.sha(path)!=cfg['data_sha256']['data/'+target+'.npz']:raise ValueError('Target changed')
    # Only candidate IDs and years, no target labels/weights.
    with np.load(path,allow_pickle=False) as data:
        ids=data['candidate_ids'][data['candidate_year']==2015]
    expected=common.read(root/'SELECTION_RECORD.json')
    records={}
    for model in cfg['models']:
        for seed in cfg['seeds']:
            key=model+'/'+str(seed);folder=root/model/('seed%d'%seed)
            checkpoint=folder/'selected.pt';pred=folder/'TARGET_PREDICTIONS.npz'
            item=common.read(folder/'PREDICTED.json')
            if common.sha(checkpoint)!=expected[key] or item['checkpoint_sha256']!=expected[key]:
                raise ValueError('Selected checkpoint changed: '+key)
            if common.sha(pred)!=item['prediction_sha256'] or item['target_sha256']!=common.sha(path):
                raise ValueError('Target prediction or data changed: '+key)
            if item['target_labels_read'] or item['target_weights_read']:
                raise ValueError('Target supervision was opened before lock: '+key)
            with np.load(pred,allow_pickle=False) as f:
                if not np.array_equal(f['candidate_ids'],ids):raise ValueError('Target candidate mismatch: '+key)
                if f['logits'].shape!=(5,len(ids)) or f['thresholds'].shape!=(5,):raise ValueError('Prediction dimensions differ: '+key)
                if not np.isfinite(f['logits']).all() or not np.isfinite(f['thresholds']).all():raise ValueError('Nonfinite logits/thresholds: '+key)
            records[key]=item['prediction_sha256']
    if len(records)!=len(cfg['models'])*len(cfg['seeds']):raise ValueError('Not all predictions locked')
    lock=dict(protocol='four_source_external',target=target,
              target_sha256=common.sha(path),checkpoint_sha256=expected,
              prediction_sha256=records,candidate_count=len(ids),
              target_labels_read=False,target_weights_read=False,
              all_predictions_frozen_before_target_scoring=True)
    lock_path=root/'PREDICTION_LOCK.json'
    if lock_path.exists() and common.read(lock_path)!=lock:raise ValueError('Earlier prediction lock differs')
    common.write(lock_path,lock)
    print('PREDICTION_LOCKED',len(records),'tasks',flush=True)
    return lock


def evaluate(cfg, target_path, prediction, calibration_lock=None):
    target = cfg['holdout']
    with np.load(target_path, allow_pickle=False) as data:
        mask=data['candidate_year']==2015
        labels=data['labels'][mask].astype(int)
        weights=data['weights'][mask].astype(float)
        groups=data['groups'][mask]
        candidate_ids=data['candidate_ids'][mask]
    if not np.isin(labels,[0,1]).all() or not np.isfinite(weights).all() or (weights<0).any():
        raise ValueError('Invalid frozen target labels or weights')
    if weights[labels==0].sum()<=0 or weights[labels==1].sum()<=0:
        raise ValueError('Both target classes need positive weight')
    rows=[]
    for model in cfg['models']:
        for seed in cfg['seeds']:
            with np.load(prediction(model, seed), allow_pickle=False) as f:
                if not np.array_equal(f['candidate_ids'], candidate_ids):
                    raise ValueError(f'Prediction candidate order differs: {model}/{seed}')
                for i in range(5):
                    z=f['logits'][i];raw_threshold=float(f['thresholds'][i])
                    threshold,threshold_origin=calibrated_threshold(
                        calibration_lock or {},model,seed,i,raw_threshold)
                    row=dict(model=model,seed=seed,target=target,
                        mode=str(f['modes'][i]),removal=float(f['removals'][i]),
                        mask_seed=int(f['mask_seeds'][i]),
                        macro_f1=float(f1_score(labels,z>=threshold,average='macro',sample_weight=weights,zero_division=0)),
                        ap_raw_logit=float(average_precision_score(labels,z,sample_weight=weights)),
                        threshold_logit=threshold,threshold_refitted=False)
                    if calibration_lock and calibration_lock.get('active'):
                        row.update(raw_source_threshold_logit=raw_threshold,
                                   threshold_origin=threshold_origin,
                                   coverage_calibration_active=(model==calibration_lock['calibrated_model']))
                    rows.append(row)
    summary={}
    for model in cfg['models']:
        source=[r for r in rows if r['model']==model]
        vals={}
        for metric in ('macro_f1','ap_raw_logit'):
            by_seed={str(seed):100*statistics.mean(r[metric] for r in source if r['seed']==seed and r['mode']=='station') for seed in cfg['seeds']}
            clean={str(seed):100*next(r[metric] for r in source if r['seed']==seed and r['mode']=='clean') for seed in cfg['seeds']}
            numbers=list(by_seed.values())
            vals[metric]=dict(station_by_seed_percent=by_seed,clean_by_seed_percent=clean,
                station_mean_percent=statistics.mean(numbers),station_seed_sd_percent=statistics.stdev(numbers) if len(numbers)>1 else 0.,
                clean_mean_percent=statistics.mean(clean.values()))
        summary[model]=vals
    controls=dict(candidate_count=len(labels),positive_count=int((labels==1).sum()),
            negative_count=int((labels==0).sum()),distinct_group_count=len(set(groups)),
            weighted_positive_prevalence_percent=100*float(weights[labels==1].sum()/weights.sum()))
    return controls, summary, rows


def score(root):
    cfg=common.read(root/'RUN.json');target=cfg['holdout']
    lock=prediction_lock(root)
    calibration=coverage_calibration_lock(root,lock)

    def prediction(model, seed):
        key = f'{model}/{seed}'
        path = root / model / f'seed{seed}' / 'TARGET_PREDICTIONS.npz'
        if common.sha(path) != lock['prediction_sha256'][key]:
            raise ValueError('Prediction changed after lock: ' + key)
        return path

    controls, summary, rows = evaluate(cfg, common.ROOT / 'data' / f'{target}.npz', prediction,
                                      calibration_lock=calibration)
    report=dict(protocol='four_source_external_one_frozen_target',target=target,
        source_basins=cfg['source_basins'],target_sha256=lock['target_sha256'],
        prediction_lock_sha256=common.sha(root/'PREDICTION_LOCK.json'),
        coverage_calibration_lock_sha256=common.sha(root/'COVERAGE_CALIBRATION_LOCK.json'),
        coverage_calibration_active=calibration['active'],
        calibration_target_labels_read=calibration['target_labels_read'],
        calibration_target_weights_read=calibration['target_weights_read'],
        estimator_contract=core_report_contract(lock['candidate_count'], calibration['active']),
        controls=controls,
        summary=summary,rows=rows,
        metric=('source-only pooled median threshold; for HydroTPC with N>=200, label-free '
                'same-seed/same-view GraphGPS positive-count calibration after prediction lock; '
                'group-weighted macro F1 and raw-logit AP; two reserved station-mask severities × two seeds; clean separate'),
        target_labels_used_for_training=False,target_labels_used_for_selection=False,threshold_refitted=False)
    if cfg['stage'] in ('ablation_formal','boundary_formal','scale_formal'):
        archived, archive_hash = check_archive()
        if controls != archived['report']['controls']:
            raise ValueError('Ablation target evaluation set differs')
        compare(root, cfg, summary, archived, archive_hash)
        if cfg['stage']=='boundary_formal':
            compare_boundary_components(root, cfg, report, archived, archive_hash)
        elif cfg['stage']=='scale_formal':
            compare_scale_training(root, cfg, report, archived, archive_hash)
    common.write(root/'REPORT.json',report)
    lines=['model | masked F1% | masked AP% | clean F1% | clean AP%']
    for model,values in summary.items():
        lines.append('%s | %.3f | %.3f | %.3f | %.3f'%(model,
            values['macro_f1']['station_mean_percent'],values['ap_raw_logit']['station_mean_percent'],
            values['macro_f1']['clean_mean_percent'],values['ap_raw_logit']['clean_mean_percent']))
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    common.write(root/'COMPLETE.json',dict(status='COMPLETE_STOPPED',prediction_lock_sha256=report['prediction_lock_sha256'],
        coverage_calibration_lock_sha256=report['coverage_calibration_lock_sha256'],
        coverage_calibration_active=report['coverage_calibration_active'],
        target=target,models=cfg['models'],seeds=cfg['seeds']))
