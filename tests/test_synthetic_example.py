"""Checks label isolation and resistance to prediction tampering on toy inputs."""
import json
import shutil

import numpy as np
import pytest
from numpy.lib.npyio import NpzFile

from examples.synthetic_quickstart import run
from examples.verify_synthetic import verify
from hydro_tpc.target import load_features
from scripts.synthetic_fixture import make_npz


def test_target_loader_does_not_read_labels(tmp_path, monkeypatch):
    path = tmp_path / 'toy.npz'
    make_npz(path, year=2015)
    original = NpzFile.__getitem__

    def guarded(self, key):
        if key in ('labels', 'weights'):
            raise AssertionError('Target label array accessed before prediction')
        return original(self, key)

    monkeypatch.setattr(NpzFile, '__getitem__', guarded)
    graph = load_features(path, 'SYNTHETIC_TARGET', np.zeros(4), np.ones(4), 'cpu')
    assert len(graph['candidate_ids']) == 4


def test_lock_rejects_tampered_predictions(tmp_path):
    run(tmp_path)
    assert verify(tmp_path)['hashes_verified']
    p = tmp_path / 'PREDICTIONS.npz'
    with p.open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='Hash mismatch'):
        verify(tmp_path)
