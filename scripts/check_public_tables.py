"""Check released S3/S4 CSV cells against their archived aggregate JSON sources.

This is a consistency check, not a recomputation from private candidates.
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rounded_equal(csv_value, raw, places=6):
    return abs(float(csv_value) - float(raw)) <= 0.5 * 10 ** (-places) + 1e-9


def verify():
    table2 = list(csv.DictReader((ROOT / 'results/Table_2_Main_Results.csv').open()))
    assert len(table2) == 8
    assert len({r['method'] for r in table2}) == 8
    s3_main = json.loads((ROOT / 'results/HydroTPC_S3_135_GroupBootstrap_5000.json').read_text())
    s2 = next(r for r in csv.DictReader((ROOT / 'results/Table_S2_Class_and_AP.csv').open())
              if r['target'] == 'First external target')
    table2_by_method = {r['method']: r for r in table2}
    for method, source_key, s2_key in [('GraphGPS', 'graphgps', 'graphgps_AP_percent'),
                                       ('HydroTPC', 'v5', 'hydrotpc_AP_percent')]:
        row = table2_by_method[method]
        assert row['candidate_count'] == '135' and row['seed_count'] == '10'
        for metric, prefix in [('macro_f1', 'missing_macro_f1'), ('ap', 'missing_ap')]:
            vals = [v[source_key][metric] for v in s3_main['per_seed'].values()]
            assert len(vals) == 10
            assert rounded_equal(row[prefix + '_mean_percent'], statistics.mean(vals), 3)
            assert rounded_equal(row[prefix + '_sample_sd_pp'], statistics.stdev(vals), 3)
        assert rounded_equal(row['missing_ap_mean_percent'], s2[s2_key], 3)
    assert rounded_equal(table2_by_method['WLKS']['missing_ap_mean_percent'],
                         s2['wlks_AP_percent'], 3)
    print('PUBLIC_TABLE2_PARTIAL_CHECK 2 missing-view rows (means/SDs), 3 S2 AP means; other cells transcription-only')

    s3 = list(csv.DictReader((ROOT / 'results/Table_S3_Group_Bootstrap.csv').open()))
    for row in s3:
        record = json.loads((ROOT / 'results' / row['source_json']).read_text())
        metric = record['paired_delta'][row['metric']]
        assert int(row['overlap_groups']) == record['overlap_group_count']
        assert int(row['valid_draws']) == record['group_bootstrap']['resamples_used']
        assert int(row['rng_seed']) == record['group_bootstrap']['random_seed']
        assert row['delta_order'] == record['delta_order']
        for value, raw in zip((row['paired_delta_mean'], row['CI95_low'], row['CI95_high']),
                              (metric['mean'], *metric['confidence_95_percent'])):
            assert rounded_equal(value, raw), (row['source_json'], row['metric'], value, raw)

    s4 = list(csv.DictReader((ROOT / 'results/Table_S4_Compute.csv').open()))
    record = json.loads((ROOT / 'evidence/compute/multiscale_compute_summary.json').read_text())
    assert record['profile_count'] == 50
    for row in s4:
        group = record['groups'][row['group']]
        assert row['source_json'] == 'source-code evidence/compute/multiscale_compute_summary.json'
        assert int(row['candidates']) == group['scale']
        assert row['model'] == group['model']
        assert row['GPU'] == group['device_name']
        expected = (group['phase_ms']['total_ms']['mean'], group['phase_ms']['total_ms']['sd'],
                    group['cuda_peak_allocated_bytes']['mean'] / 2**20,
                    group['cuda_peak_allocated_bytes']['sd'] / 2**20)
        for value, raw in zip((row['full_view_ms_mean'], row['full_view_ms_sample_sd'],
                               row['peak_MiB_mean'], row['peak_MiB_sd']), expected):
            assert rounded_equal(value, raw), (row['group'], value, raw)
        profiles = sorted((ROOT / 'evidence/compute/profiles').glob(
            f"{group['scale']}_{group['model']}_seed*.json"))
        assert len(profiles) == 10, row['group']
        entries = [json.loads(p.read_text()) for p in profiles]
        assert sorted(e['seed'] for e in entries) == sorted(record['seeds'])
        seed_means = [statistics.mean(rep['total_ms'] for rep in e['repeats']) for e in entries]
        assert abs(statistics.mean(seed_means) - group['phase_ms']['total_ms']['mean']) < 1e-8
        assert abs(statistics.stdev(seed_means) - group['phase_ms']['total_ms']['sd']) < 1e-8
    print('PUBLIC_TABLES_PASS', len(s3), 'S3 rows,', len(s4), 'S4 rows')

    # Table 4 is primarily a faithful transcription. Only its two 688 rows have
    # public per-seed aggregates; S2 cross-checks AP means but is itself an aggregate.
    table4 = list(csv.DictReader((ROOT / 'results/Table_4_Other_Targets.csv').open()))
    assert len(table4) == 9
    assert len({(r['target'], r['method']) for r in table4}) == 9
    s3_688 = json.loads((ROOT / 'results/HydroTPC_S3_688_GroupBootstrap_5000.json').read_text())
    for method, arm in (('GraphGPS', 'global_topology_anchor'),
                        ('HydroTPC', 'HydroTPC_scale_aware')):
        row = next(r for r in table4 if r['target'] == 'Medium scale' and r['method'] == method)
        assert row['candidate_count'] == '688' and row['seed_count'] == '10'
        for metric, prefix in (('macro_f1', 'missing_macro_f1'), ('ap', 'missing_ap')):
            vals = [v[arm][metric] for v in s3_688['per_seed'].values()]
            assert len(vals) == 10
            assert rounded_equal(row[prefix + '_mean_percent'], statistics.mean(vals), 3)
            assert rounded_equal(row[prefix + '_sample_sd_pp'], statistics.stdev(vals), 3)
    s2_rows = {r['target']: r for r in csv.DictReader((ROOT / 'results/Table_S2_Class_and_AP.csv').open())}
    s2_targets = {'Liaohe': 'Liaohe', 'Medium scale': '688 frozen replay',
                  'Yangtze': 'Yangtze'}
    for row in table4:
        key = row['method'].lower() + '_AP_percent'
        assert rounded_equal(row['missing_ap_mean_percent'],
                             s2_rows[s2_targets[row['target']]][key], 3)
    print('PUBLIC_TABLE4_PARTIAL_CHECK 2 replay rows (means/SDs), 9 S2 AP means; other cells transcription-only')


if __name__ == '__main__':
    verify()
