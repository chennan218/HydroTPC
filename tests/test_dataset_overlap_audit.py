import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset_overlap_audit.py"
SPEC = importlib.util.spec_from_file_location("dataset_overlap_audit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_npz(path, candidate_ids, groups, dates, nodes=None, candidates=None):
    values = dict(candidate_ids=np.asarray(candidate_ids), groups=np.asarray(groups),
                  candidate_dates=np.asarray(dates), candidate_year=np.repeat(2015, len(dates)),
                  labels=np.zeros(len(dates)), weights=np.ones(len(dates)))
    if nodes is not None:
        values.update(node_ids=np.asarray(nodes), candidates=np.asarray(candidates))
    np.savez(path, **values)


def test_audit_computes_overlap_without_reading_supervision(tmp_path):
    left = tmp_path / "left.npz"
    right = tmp_path / "right.npz"
    write_npz(left, ["a", "b"], ["g1", "g2"], ["2015-01", "2015-02"],
              ["n1", "n2", "n3"], [[0, 1], [1, 2]])
    write_npz(right, ["b", "c"], ["g2", "g3"], ["2015-02", "2015-03"],
              ["n1", "n2", "n3"], [[1, 2], [0, 2]])
    result = MODULE.audit([MODULE.load_dataset(f"left={left}", 2015),
                           MODULE.load_dataset(f"right={right}", 2015)])
    pair = result["pairwise"][0]
    assert result["supervision_read"] is False
    assert pair["candidate_id"]["intersection"] == 1
    assert pair["overlap_group"]["intersection"] == 1
    assert pair["candidate_date"]["intersection"] == 1
    assert pair["dated_member_signature"]["intersection"] == 1


def test_missing_node_ids_is_not_reported_as_zero(tmp_path):
    left = tmp_path / "left.npz"
    right = tmp_path / "right.npz"
    write_npz(left, ["a"], ["g1"], ["2015-01"])
    write_npz(right, ["b"], ["g2"], ["2015-02"])
    result = MODULE.audit([MODULE.load_dataset(f"left={left}", 2015),
                           MODULE.load_dataset(f"right={right}", 2015)])
    members = result["pairwise"][0]["dated_member_signature"]
    assert members["status"] == "not_computable"
    assert members["intersection"] is None
