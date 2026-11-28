"""Pair the original-view, normalized-view, and full training objectives."""
import json
import statistics

from . import common
from .ablations import SCALE_VARIANT
from .boundary_comparison import JOINT_REPORT, JOINT_SHA256, METRICS, index_scores, paired_stats

ORIGINAL_VIEW = 'without_structure_normalization'
CONTRASTS = {
    'normalized_view_task': (SCALE_VARIANT, ORIGINAL_VIEW),
    'scale_consistency': ('full', SCALE_VARIANT),
}


def compare_scale_training(root, run, report, archived, archived_hash):
    prior_path = common.ROOT / JOINT_REPORT
    if common.sha(prior_path) != JOINT_SHA256:
        raise ValueError('Original-view reference report differs from the frozen upload')
    original = json.loads(prior_path.read_bytes())
    full = archived['report']
    fields = ('target', 'target_sha256', 'controls', 'source_basins', 'metric',
              'threshold_refitted', 'target_labels_used_for_training', 'target_labels_used_for_selection')
    for field in fields:
        if original[field] != full[field] or report[field] != full[field]:
            raise ValueError(f'Comparison metadata differs: {field}')
    if set(report['summary']) != {SCALE_VARIANT}:
        raise ValueError('Unexpected structure-scale ablation model')

    seeds = run['seeds']
    config = run['config']
    masked = [('station', removal, mask) for removal in config['selection_removals']
              for mask in config['reserved_mask_seeds']]
    clean = [('clean', 0., 0)]
    cases = clean + masked
    scores = {
        ORIGINAL_VIEW: index_scores(original, ORIGINAL_VIEW, seeds, cases),
        SCALE_VARIANT: index_scores(report, SCALE_VARIANT, seeds, cases),
        'full': index_scores(full, archived['config']['paper_model_internal_id'], seeds, cases),
    }
    scenarios = {'missing': masked, 'clean': clean, **{
        f'missing_{removal:.0%}': [case for case in masked if case[1] == removal]
        for removal in config['selection_removals']}}
    groups = {}
    for scenario, selected in scenarios.items():
        groups[scenario] = {}
        for metric in METRICS:
            by_model = {
                model: {str(seed): statistics.mean(index[(seed, *case)][metric] for case in selected)
                        for seed in seeds}
                for model, index in scores.items()
            }
            differences = {name: {seed: by_model[high][seed] - by_model[low][seed] for seed in by_model[high]}
                           for name, (high, low) in CONTRASTS.items()}
            if scenario == 'missing':
                contrasts = {name: paired_stats(values) for name, values in differences.items()}
                first, second = sorted(contrasts.values(), key=lambda values: values['p_sign_flip'])
                first['p_holm'] = min(1., 2 * first['p_sign_flip'])
                second['p_holm'] = max(first['p_holm'], second['p_sign_flip'])
            else:
                contrasts = {name: dict(mean_pp=statistics.mean(values.values()), by_seed_pp=values)
                             for name, values in differences.items()}
            groups[scenario][metric] = dict(
                model_mean_percent={name: statistics.mean(values.values()) for name, values in by_model.items()},
                model_seed_sd_percent={name: statistics.stdev(values.values()) for name, values in by_model.items()},
                model_by_seed_percent=by_model, contrasts=contrasts)

    common.write(root/'SCALE_COMPARISON.json', dict(
        target=run['holdout'], seeds=seeds, historical_report_sha256=archived_hash,
        historical_prediction_lock_sha256=full['prediction_lock_sha256'],
        original_view_report_sha256=JOINT_SHA256,
        original_view_prediction_lock_sha256=original['prediction_lock_sha256'],
        normalized_view_prediction_lock_sha256=report['prediction_lock_sha256'],
        inference='follow-up mechanism analysis; paired seed sign-flip tests, Holm over two contrasts per pooled missingness metric; other cases descriptive',
        scenarios=groups))
    lines = ['model | missing Macro-F1% | missing AP% | clean Macro-F1% | clean AP%']
    for model in scores:
        values = [groups[scenario][metric]['model_mean_percent'][model]
                  for scenario in ('missing', 'clean') for metric in METRICS]
        lines.append(f"{model} | " + ' | '.join(f'{value:.3f}' for value in values))
    lines.append('\ncontrast | metric | mean pp | 95% paired t interval | Holm p')
    for metric in METRICS:
        for name, row in groups['missing'][metric]['contrasts'].items():
            lo, hi = row['ci95_t_pp']
            lines.append(f"{name} | {metric} | {row['mean_pp']:+.3f} | [{lo:.3f}, {hi:.3f}] | {row['p_holm']:.4f}")
    (root/'SCALE_COMPARISON.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
