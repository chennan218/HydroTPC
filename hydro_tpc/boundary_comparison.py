"""Pair a 2 × 2 component comparison on the frozen target."""
import hashlib
import itertools
import json
import math
import statistics

from scipy.stats import t

from . import common
from .ablations import SPLIT_VARIANTS

JOINT_REPORT = 'config/JOINT_ABLATION_REPORT.json'
JOINT_SHA256 = '9f6e1575cc7fa60c7e40e6e21f4d2da8dcf87fe446d244e38e0bc4968026466d'
# Each tuple compares two conditions on the same seed and mask set.
CONTRASTS = {
    'boundary_with_direction': ('full', 'without_boundary'),
    'boundary_without_direction': ('without_direction', 'without_boundary_direction'),
    'direction_with_boundary': ('full', 'without_direction'),
    'direction_without_boundary': ('without_boundary', 'without_boundary_direction'),
}
METRICS = ('macro_f1', 'ap_raw_logit')


def index_scores(report, model, seeds, cases):
    scores = {}
    for row in report['rows']:
        if row['model'] != model:
            continue
        key = (row['seed'], row['mode'], row['removal'], row['mask_seed'])
        if key in scores or row['target'] != report['target'] or row['threshold_refitted']:
            raise ValueError(f'Invalid case or target-fitted threshold: {model} {key}')
        values = {metric: 100 * row[metric] for metric in METRICS}
        if any(not -1e-10 <= value <= 100 + 1e-10 for value in values.values()):
            raise ValueError(f'Invalid metric: {model} {key}')
        scores[key] = values
    expected = {(seed, *case) for seed in seeds for case in cases}
    if scores.keys() != expected:
        raise ValueError(f'Case coverage differs for {model}')
    return scores


def paired_stats(values):
    samples = list(values.values())
    mean = statistics.mean(samples)
    width = t.ppf(.975, len(samples) - 1) * statistics.stdev(samples) / math.sqrt(len(samples))
    observed = abs(sum(samples))
    flips = itertools.product((-1, 1), repeat=len(samples))
    p = sum(abs(sum(x * s for x, s in zip(samples, signs))) >= observed - 1e-12 for signs in flips) / 2**len(samples)
    return dict(mean_pp=mean, ci95_t_pp=[mean - width, mean + width], p_sign_flip=p,
                positive_seed_count=sum(value > 1e-12 for value in samples), by_seed_pp=values)


def compare_boundary_components(root, run, report, archived, archived_hash):
    raw = (common.ROOT / JOINT_REPORT).read_bytes()
    if hashlib.sha256(raw).hexdigest() != JOINT_SHA256:
        raise ValueError('Joint ablation reference report differs from the frozen upload')
    joint = json.loads(raw)
    full = archived['report']
    for field in ('target', 'target_sha256', 'controls', 'source_basins', 'metric',
                  'threshold_refitted', 'target_labels_used_for_training', 'target_labels_used_for_selection'):
        if joint[field] != full[field] or report[field] != full[field]:
            raise ValueError(f'Comparison metadata differs: {field}')
    if set(report['summary']) != set(SPLIT_VARIANTS):
        raise ValueError('Split ablation report has unexpected models')

    seeds = run['seeds']
    config = run['config']
    masked = [('station', removal, mask) for removal in config['selection_removals']
              for mask in config['reserved_mask_seeds']]
    cases = [('clean', 0., 0), *masked]
    scores = {
        'full': index_scores(full, archived['config']['paper_model_internal_id'], seeds, cases),
        'without_boundary_direction': index_scores(joint, 'without_boundary_direction', seeds, cases),
        **{model: index_scores(report, model, seeds, cases) for model in SPLIT_VARIANTS},
    }
    scenarios = {'missing': masked, 'clean': cases[:1], **{
        f'missing_{removal:.0%}': [case for case in masked if case[1] == removal]
        for removal in config['selection_removals']}}
    groups = {}
    for scenario, selected in scenarios.items():
        groups[scenario] = {}
        for metric in METRICS:
            by_model = {model: {str(seed): statistics.mean(index[(seed, *case)][metric] for case in selected)
                                for seed in seeds} for model, index in scores.items()}
            deltas = {name: {s: by_model[left][s] - by_model[right][s] for s in by_model[left]}
                      for name, (left, right) in CONTRASTS.items()}
            deltas['interaction'] = {s: deltas['boundary_with_direction'][s] - deltas['boundary_without_direction'][s]
                                     for s in by_model['full']}
            result = dict(model_mean_percent={m: statistics.mean(values.values()) for m, values in by_model.items()},
                          model_by_seed_percent=by_model)
            if scenario == 'missing':
                tests = {name: paired_stats(values) for name, values in deltas.items()}
                previous = 0.
                for rank, stats in enumerate(sorted(tests.values(), key=lambda value: value['p_sign_flip'])):
                    previous = max(previous, min(1., (len(tests) - rank) * stats['p_sign_flip']))
                    stats['p_holm'] = previous
                result['contrasts'] = tests
            else:
                result['contrasts'] = {name: dict(mean_pp=statistics.mean(values.values()), by_seed_pp=values)
                                       for name, values in deltas.items()}
            groups[scenario][metric] = result

    common.write(root/'BOUNDARY_COMPARISON.json', dict(
        target=run['holdout'], seeds=seeds, historical_report_sha256=archived_hash,
        historical_prediction_lock_sha256=full['prediction_lock_sha256'],
        joint_report_sha256=JOINT_SHA256, joint_prediction_lock_sha256=joint['prediction_lock_sha256'],
        split_prediction_lock_sha256=report['prediction_lock_sha256'],
        inference='paired seed sign-flip tests, Holm over five contrasts per pooled missingness metric; other cases descriptive',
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
    (root/'BOUNDARY_COMPARISON.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
