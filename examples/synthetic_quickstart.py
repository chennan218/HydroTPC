"""CPU demonstration of the released HydroTPC model and locked target scoring.

Toy data exercise the actual HydroRebuild forward path. This is not a rerun of
any numerical result reported in the manuscript.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from hydro_tpc.model import HydroRebuild
from hydro_tpc.target import load_features
from scripts.synthetic_fixture import make_npz


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def train_graph(path, center, scale):
    with np.load(path, allow_pickle=False) as z:
        raw = {key: z[key] for key in
               ('values', 'observed', 'context', 'edges', 'candidates',
                'labels', 'node_dates')}
    width = int(np.sum(raw['node_dates'] == raw['node_dates'][0]))
    return ({'values': torch.as_tensor(np.clip((raw['values'] - center) / scale,
                                               -20, 20) * raw['observed']),
             'observed': torch.as_tensor(raw['observed']),
             'context': torch.as_tensor(raw['context']),
             'edges': torch.as_tensor(raw['edges'], dtype=torch.long),
             'candidates': torch.as_tensor(raw['candidates'], dtype=torch.long),
             'physical_width': width}, torch.as_tensor(raw['labels']))


def source_only_stats(paths):
    observed = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            mask = z['observed'].astype(bool)
            vals = z['values']
            observed.append([vals[:, :, j][mask[:, :, j]] for j in range(4)])
    columns = [np.concatenate([row[j] for row in observed]) for j in range(4)]
    center = np.asarray([np.median(x) for x in columns], dtype=np.float32)
    scale = np.asarray([max((np.percentile(x, 75) - np.percentile(x, 25)) / 1.349,
                            0.05) for x in columns], dtype=np.float32)
    return center, scale


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    source_paths = [output / ('SOURCE_%d.npz' % year) for year in (2012, 2013, 2014)]
    target_path = output / 'TARGET_2015.npz'
    for year, path in zip((2012, 2013, 2014), source_paths):
        make_npz(path, year=year)
    make_npz(target_path, year=2015)
    center, scale = source_only_stats(source_paths)
    train = [train_graph(path, center, scale) for path in source_paths]
    config = {'hidden': 16, 'dropout': 0., 'node_layers': 1, 'candidate_layers': 1}
    model = HydroRebuild('hydro_rebuild_full', config)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for _ in range(30):
        optimizer.zero_grad()
        loss = sum(F.binary_cross_entropy_with_logits(model(model.prepare(graph))['logits'], label)
                   for graph, label in train) / len(train)
        loss.backward()
        optimizer.step()
    checkpoint = output / 'MODEL_STATE.pt'
    torch.save(model.state_dict(), checkpoint)

    # The target feature loader explicitly discards labels and weights.
    model.eval()
    with torch.no_grad():
        graph = load_features(target_path, 'SYNTHETIC_TARGET', center, scale, 'cpu')
        logits = model(model.prepare(graph))['logits'].detach().numpy()
    candidate_ids = graph['candidate_ids']
    mask = graph['val'].numpy()
    predictions = output / 'PREDICTIONS.npz'
    np.savez(predictions, candidate_ids=candidate_ids[mask], logits=logits[mask],
             probabilities=1 / (1 + np.exp(-logits[mask])))
    lock = {'example_only': True, 'target_labels_opened_before_lock': False,
            'prediction_sha256': digest(predictions), 'checkpoint_sha256': digest(checkpoint),
            'target_npz_sha256': digest(target_path),
            'source_npz_sha256': {p.name: digest(p) for p in source_paths},
            'training_source_years': [2012, 2013, 2014], 'target_year': 2015,
            'threshold': 0.5, 'torch_version': torch.__version__, 'config': config}
    (output / 'PREDICTION_LOCK.json').write_text(json.dumps(lock, indent=2) + '\n')
    from examples.verify_synthetic import verify
    report = verify(output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('outputs/synthetic_quickstart'))
    run(parser.parse_args().output)
