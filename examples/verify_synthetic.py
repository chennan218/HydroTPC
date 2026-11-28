"""Independent, NumPy-only verification of the locked synthetic predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(output):
    lock = json.loads((output / 'PREDICTION_LOCK.json').read_text())
    for path, expected in [
        (output / 'PREDICTIONS.npz', lock['prediction_sha256']),
        (output / 'MODEL_STATE.pt', lock['checkpoint_sha256']),
        (output / 'TARGET_2015.npz', lock['target_npz_sha256']),
    ] + [(output / name, expected) for name, expected in lock['source_npz_sha256'].items()]:
        if digest(path) != expected:
            raise ValueError('Hash mismatch: ' + path.name)
    if not lock['example_only'] or lock['target_labels_opened_before_lock']:
        raise ValueError('Invalid demo lock')
    with np.load(output / 'PREDICTIONS.npz', allow_pickle=False) as prediction:
        ids, scores = prediction['candidate_ids'], prediction['probabilities']
    # Opening target labels is strictly after prediction and input hashes pass.
    with np.load(output / 'TARGET_2015.npz', allow_pickle=False) as target:
        mask = target['candidate_year'] == lock['target_year']
        if not np.array_equal(ids, target['candidate_ids'][mask]):
            raise ValueError('Target candidate order changed')
        labels = target['labels'][mask].astype(int)
    if len(scores) != len(labels) or not np.all(np.isfinite(scores)):
        raise ValueError('Invalid scores')
    predicted = scores >= lock['threshold']
    f1 = []
    for cls in (0, 1):
        tp = int(np.sum((predicted == cls) & (labels == cls)))
        fp = int(np.sum((predicted == cls) & (labels != cls)))
        fn = int(np.sum((predicted != cls) & (labels == cls)))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
    order = np.argsort(-scores, kind='stable')
    ranked = labels[order] == 1
    ap = float(np.sum((np.cumsum(ranked) / np.arange(1, len(ranked) + 1))[ranked])
               / max(int(ranked.sum()), 1))
    report = {'scope': 'synthetic demonstration only; no manuscript score',
              'candidate_count': len(labels), 'macro_f1': float(np.mean(f1)),
              'average_precision': ap, 'prediction_sha256': lock['prediction_sha256'],
              'hashes_verified': True}
    (output / 'REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('outputs/synthetic_quickstart'))
    print(json.dumps(verify(parser.parse_args().output), indent=2))
