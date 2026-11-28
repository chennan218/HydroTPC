"""Verify released author-generated checkpoints, prediction arrays and locks."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'model_artifacts'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = json.loads((ROOT / 'ARTIFACT_MANIFEST.json').read_text())
    assert manifest['file_count'] == len(manifest['files']) == 162
    for item in manifest['files']:
        path = ROOT / item['path']
        assert path.is_file() and path.stat().st_size == item['size_bytes']
        assert sha(path) == item['sha256'], item['path']
    for family, target in (('replay_688', 'midscale_external'), ('yangtze', 'yangtze_24')):
        for seed in (42, 142, 242, 342, 442, 542, 642, 742, 842, 942):
            directory = ROOT / family / f'seed{seed}' / target
            lock = json.loads((directory / 'PREDICTION_LOCK.json').read_text())
            assert lock['target_labels_read'] is False
            assert sha(directory / 'PREDICTIONS.npz') == lock['prediction_sha256']
    first = ROOT / 'first_135'
    lock = json.loads((first / 'PREDICTION_LOCK.json').read_text())
    assert len(lock['prediction_sha256']) == 80
    for key, digest in lock['prediction_sha256'].items():
        model, seed = key.split('/')
        assert sha(first / model / f'seed{seed}' / 'TARGET_PREDICTIONS.npz') == digest
    wlks_hashes = {sha(first / 'wlks' / f'seed{seed}' / 'TARGET_PREDICTIONS.npz')
                   for seed in (42, 142, 242, 342, 442, 542, 642, 742, 842, 942)}
    assert len(wlks_hashes) == 1
    print('MODEL_ARTIFACTS_PASS', len(manifest['files']), 'files; 20 checkpoints; 100 predictions')
    print('WLKS_PREDICTIONS_IDENTICAL 10 seed-labelled files; target-label rescoring unavailable')


if __name__ == '__main__':
    verify()
