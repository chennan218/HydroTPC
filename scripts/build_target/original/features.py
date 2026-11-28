"""Build retrospective temporal evaluation files from frozen PGLEN annotations.

No parameter fitting, model evaluation, or modifications to source data.
Requires numpy only; compatible with Python 3.9.
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import numpy as np

INDICATORS = ('DO', 'CODMn', 'NH4N', 'pH')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def date(value):
    return dt.date.fromisoformat(str(value)[:10])


def features(dates, n, station_at, lookup, static):
    values = np.zeros((len(dates)*n, 2, 4), np.float32)
    observed = np.zeros_like(values)
    context = np.tile(static, (len(dates), 1))
    for si, when in enumerate(dates):
        # Exact calendar encoding recovered and replayed on all old snapshots.
        angle = 2*math.pi*(when.isocalendar()[1]-1)/53
        context[si*n:(si+1)*n, :2] = (math.sin(angle), math.cos(angle))
        for node, station in station_at.items():
            for ti, lag in enumerate((-7, 0)):
                row = lookup.get((station, str(when+dt.timedelta(days=lag))), {})
                for j, indicator in enumerate(INDICATORS):
                    try:
                        v = float(row.get(indicator, ''))
                    except (ValueError, TypeError):
                        continue
                    if not math.isfinite(v):
                        continue
                    values[si*n+node, ti, j] = math.log1p(v) if j < 3 else v
                    observed[si*n+node, ti, j] = 1
    return values, observed, context


def group_weights(rows, basin, year):
    # New label-blind bounded-span grouping; never reuses label-stratified groups.
    clusters = []
    assignments = []
    for row in rows:
        when = date(row['anchor_date'])
        stations = set(row['station_ids'].split(';'))
        candidates = []
        for i, c in enumerate(clusters):
            if (when-c['date']).days > 14:
                continue
            overlap = len(stations & c['stations'])/len(stations | c['stations'])
            if overlap >= .5:
                candidates.append((overlap, -i, i))
        if candidates:
            chosen = max(candidates)[2]
        else:
            chosen = len(clusters)
            clusters.append({'date': when, 'stations': stations})
        assignments.append(chosen)
    counts = collections.Counter(assignments)
    groups = np.array(['%s:%s:G%05d' % (basin, year, i) for i in assignments])
    weights = np.array([1/counts[i] for i in assignments], np.float32)
    return groups, weights, len(clusters)


def run(reference, output):
    manifest = json.loads((reference/'guard_manifest.json').read_text())
    for key, filename in [('pool','candidate_pool_unambiguous.csv'),
                          ('raw','station_week_features_and_labels.csv'),
                          ('templates','candidate_template_nodes.csv')]:
        assert digest(reference/filename) == manifest['input_table_sha256'][key], key+' hash mismatch'
    pool = table(reference/'candidate_pool_unambiguous.csv')
    by_id = {r['candidate_id']: r for r in pool}
    assert len(by_id) == len(pool), 'Duplicate candidate ID'
    station_rows = table(reference/'station_week_features_and_labels.csv')
    lookup = {(r['MonitoringLocationIdentifier'], r['date']): r for r in station_rows}
    assert len(lookup) == len(station_rows), 'Duplicate station/date'
    template_rows = table(reference/'candidate_template_nodes.csv')
    report = {'training': False, 'labels_recomputed': False,
              'independent_blind_test': False,
              'label_source': 'exact frozen original candidate pool, not official event truth',
              'source_hashes': {p.name: digest(p) for p in reference.iterdir() if p.is_file()},
              'template_hash_resolved': 'manifest templates means candidate_template_nodes.csv',
              'group_rule': 'per basin/year, sort date/station_count/ID; span<=14d; station Jaccard>=0.5; highest similarity then earliest cluster; weight=1/group size',
              'basins': []}
    output.mkdir(parents=True, exist_ok=True)
    for basin in manifest['source_basins']:
        path = reference/(basin+'.npz')
        assert digest(path) == next(r['output_sha256'] for r in manifest['basins'] if r['basin']==basin)
        with np.load(path, allow_pickle=False) as z:
            old = {k: z[k] for k in z.files}
        n = int(sum(old['node_dates']==old['node_dates'][0]))
        nodes = table(reference/(basin+'_nodes.csv'))
        assert len(nodes) == n
        for kind in ('nodes', 'edges'):
            assert digest(reference/(basin+'_'+kind+'.csv')) == manifest['input_table_sha256'][basin+'_'+kind]
        node_index = {r['node_id']: i for i, r in enumerate(nodes)}
        station_at = {i: r['station_ids'] for i, r in enumerate(nodes) if r['station_ids']}
        assert set(station_at) == set(np.flatnonzero(old['context'][:n, 7]>.5))
        templates = collections.defaultdict(set)
        for row in template_rows:
            if row['basin_id'] == basin:
                templates[row['template_id']].add(node_index[row['node_id']])
        old_dates = [date(x) for x in old['node_dates'][::n]]
        assert np.array_equal(np.repeat([str(d) for d in old_dates], n), old['node_dates'])
        v, o, c = features(old_dates, n, station_at, lookup, old['context'][:n])
        assert np.array_equal(o, old['observed']), basin+' observation mask replay failed'
        assert np.allclose(v, old['values'], atol=1e-6, rtol=1e-6), basin+' input value replay failed'
        assert np.allclose(c, old['context'], atol=1e-6, rtol=1e-6), basin+' context replay failed'
        for i, cid in enumerate(old['candidate_ids']):
            row = by_id[str(cid)]
            assert row['basin_id']==basin and row['anchor_date']==old['candidate_dates'][i]
            assert int(row['label'])==old['labels'][i]
            members = set((old['candidates'][i][old['candidates'][i]>=0] % n).tolist())
            assert members == templates[row['template_id']], 'Template membership replay failed'
            assert {station_at[x] for x in members if x in station_at} == set(row['station_ids'].split(';'))
        summary = {'basin':basin, 'historical_candidates_replayed':len(old['labels']),
                   'historical_features_masks_context_and_templates_replayed':True, 'years':[]}
        for year in (2016, 2017, 2018):
            available = [r for r in pool if r['basin_id']==basin and date(r['anchor_date']).year==year]
            rows = [r for r in available if all((date(r['anchor_date'])+dt.timedelta(days=k)).year==year for k in (-7,7))]
            rows.sort(key=lambda r:(r['anchor_date'],int(r['station_count']),r['candidate_id']))
            if not rows:
                raise ValueError('No eligible candidates: '+basin+' '+str(year))
            dates = sorted({date(r['anchor_date']) for r in rows})
            si = {str(d):i for i,d in enumerate(dates)}
            v,o,c = features(dates,n,station_at,lookup,old['context'][:n])
            arrays = {'values':v,'observed':o,'context':c,
                      'node_year':np.repeat(year,len(v)).astype(np.int64),
                      'node_dates':np.repeat([str(d) for d in dates],n)}
            for edge_key,length_key in [('edges','edge_length'),('evidence_edges','evidence_length')]:
                mask = (old[edge_key][0]<n)&(old[edge_key][1]<n)
                edge = old[edge_key][:,mask];length=old[length_key][mask]
                arrays[edge_key] = np.concatenate([edge+i*n for i in range(len(dates))],axis=1)
                arrays[length_key] = np.tile(length,len(dates))
                # Confirm the source's static edge and length blocks repeat exactly.
                for i in range(len(old_dates)):
                    mask_i=(old[edge_key][0]//n==i)
                    assert np.array_equal(old[edge_key][:,mask_i]-i*n,edge)
                    assert np.array_equal(old[length_key][mask_i],length)
            candidates=np.full((len(rows),old['candidates'].shape[1]),-1,np.int64)
            for i,row in enumerate(rows):
                members=sorted(templates[row['template_id']])
                assert members and len(members)<=candidates.shape[1]
                candidates[i,:len(members)]=np.array(members)+si[row['anchor_date']]*n
                when=date(row['anchor_date'])
                assert all(lookup.get((st,str(when)),{}).get('complete4')=='True' for st in row['station_ids'].split(';'))
            groups,weights,count=group_weights(rows,basin,year)
            arrays.update(candidates=candidates,labels=np.array([int(r['label']) for r in rows],np.float32),
                          candidate_year=np.full(len(rows),year,np.int64),
                          candidate_dates=np.array([r['anchor_date'] for r in rows]),
                          candidate_ids=np.array([r['candidate_id'] for r in rows]),groups=groups,weights=weights)
            dest=output/str(year)/(basin+'.npz');dest.parent.mkdir(exist_ok=True)
            np.savez_compressed(dest,**arrays)
            y=arrays['labels'];summary['years'].append({'year':year,'pool_candidates':len(available),
                'boundary_dropped':len(available)-len(rows),'candidates':len(rows),
                'positive':int(sum(y)),'negative':int(len(y)-sum(y)),
                'snapshots':len(dates),'groups':count,'sha256':digest(dest)})
        report['basins'].append(summary)
        print(basin, json.dumps(summary['years']), flush=True)
    report['warning']='Frozen historical weak annotations; prior use by PGLEN/HydroFlow means not a new blind test. Existing loaders reject 2016+; a separate evaluation adapter is required. Never change the training guards to load these files.'
    (output/'BUILD_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,default=Path(__file__).resolve().parent/'reference')
    p.add_argument('--output',type=Path,default=Path('data_temporal'))
    a=p.parse_args()
    run(a.reference,a.output)
