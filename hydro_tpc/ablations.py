"""Component comparisons against the locked full model."""
import statistics

from . import common

VARIANTS = {
    'without_imputation': 'imputation',
    'without_boundary_direction': 'boundary_direction',
    'without_structure_normalization': 'structure_normalization',
    'without_hard_station_training': 'hard_station_training',
}


SPLIT_VARIANTS = ('without_boundary', 'without_direction')
SCALE_VARIANT = 'without_scale_consistency'
DISABLED_COMPONENTS = {**VARIANTS, 'without_boundary': 'boundary', 'without_direction': 'direction',
                       SCALE_VARIANT: 'scale_consistency'}


def compare(root, run, summary, historical_report, historical_report_hash):
    """Use the historical full-model scores with exactly matched seeds and inputs."""
    if run['data_sha256'] != historical_report['data_sha256'] or run['holdout'] != historical_report['report']['target']:
        raise ValueError('Ablation data differs from the historical full-model data')
    original_config = historical_report['config']
    ignored = {'models', 'formal_models', 'gpu_workers_per_device'}
    for key, value in run['config'].items():
        if key not in ignored and original_config.get(key) != value:
            raise ValueError(f'Ablation protocol differs from the full model: {key}')
    if run['seeds'] != historical_report['seeds'] or run['updates'] != historical_report['updates']:
        raise ValueError('Ablation seeds or update budget differ from the full model')
    report = historical_report['report']
    full = report['summary'][original_config['paper_model_internal_id']]
    paired = {}
    for model, metrics in summary.items():
        paired[model] = {}
        for metric, values in metrics.items():
            full_metric = full[metric]
            clean = values['clean_by_seed_percent']
            station = values['station_by_seed_percent']
            missing_delta = {s: full_metric['station_by_seed_percent'][s] - station[s] for s in station}
            clean_delta = {s: full_metric['clean_by_seed_percent'][s] - clean[s] for s in clean}
            paired[model][metric] = dict(
                missing_mean_percent=values['station_mean_percent'],
                missing_seed_sd_percent=values['station_seed_sd_percent'],
                clean_mean_percent=values['clean_mean_percent'],
                missing_full_minus_ablation_mean_pp=statistics.mean(missing_delta.values()),
                clean_full_minus_ablation_mean_pp=statistics.mean(clean_delta.values()),
                missing_full_minus_ablation_by_seed_pp=missing_delta,
                clean_full_minus_ablation_by_seed_pp=clean_delta,
            )
    result = dict(target=run['holdout'], seeds=run['seeds'], ablations=paired,
                  historical_report_sha256=historical_report_hash,
                  historical_prediction_lock_sha256=report['prediction_lock_sha256'],
                  ablation_prediction_lock_sha256=common.sha(root/'PREDICTION_LOCK.json'),
                  full_model=full)
    common.write(root/'ABLATION_COMPARISON.json', result)
    lines = ['model | missing Macro-F1% | missing AP% | clean Macro-F1% | clean AP% | full minus ablation F1 pp | full minus ablation AP pp']
    f1, ap = full['macro_f1'], full['ap_raw_logit']
    lines.append(f"HydroTPC | {f1['station_mean_percent']:.3f} | {ap['station_mean_percent']:.3f} | "
                 f"{f1['clean_mean_percent']:.3f} | {ap['clean_mean_percent']:.3f} | - | -")
    for model, metrics in paired.items():
        f1, ap = metrics['macro_f1'], metrics['ap_raw_logit']
        lines.append(f"{model} | {f1['missing_mean_percent']:.3f} | {ap['missing_mean_percent']:.3f} | "
                     f"{f1['clean_mean_percent']:.3f} | {ap['clean_mean_percent']:.3f} | "
                     f"{f1['missing_full_minus_ablation_mean_pp']:+.3f} | "
                     f"{ap['missing_full_minus_ablation_mean_pp']:+.3f}")
    (root/'ABLATION_COMPARISON.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
