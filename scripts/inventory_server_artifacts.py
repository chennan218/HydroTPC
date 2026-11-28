#!/usr/bin/env python3
"""Create a read-only inventory of candidate HydroTPC/PGLEN server artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        return {"_read_error": f"{type(error).__name__}: {error}"}


def run_record(path):
    data = safe_json(path)
    root = path.parent
    locks = [name for name in ("PREDICTION_LOCK.json", "PREDICTIONS_LOCKED.json",
                               "COVERAGE_CALIBRATION_LOCK.json",
                               "SCALE_AWARE_ROUTE_DECISION.json", "REPORT.json",
                               "SCALE_AWARE_ROUTING_REPORT.json", "COMPLETE.json")
             if (root / name).is_file()]
    return {
        "run_json": str(path), "run_root": str(root), "run_json_sha256": sha256(path),
        "stage": data.get("stage"), "protocol": data.get("protocol"),
        "holdout": data.get("holdout"), "models": data.get("models"),
        "seeds": data.get("seeds"), "available_top_level_locks": locks,
    }


def protocol_record(path):
    data = safe_json(path)
    root = path.parent
    return {"protocol_json": str(path), "protocol_root": str(root),
            "protocol_sha256": sha256(path), "seeds": data.get("seeds"),
            "target_keys": sorted(data.get("targets", {})),
            "scale_report_present": (root / "SCALE_AWARE_ROUTING_REPORT.json").is_file(),
            "prediction_lock_present": (root / "PREDICTIONS_LOCKED.json").is_file()}


def npz_record(path):
    try:
        with np.load(path, allow_pickle=False) as source:
            files = set(source.files)
            count = int(len(source["candidate_ids"])) if "candidate_ids" in files else None
            years = (sorted(np.unique(source["candidate_year"]).astype(int).tolist())
                     if "candidate_year" in files else None)
            safe_schema = {name: {"shape": list(source[name].shape),
                                  "dtype": str(source[name].dtype)}
                           for name in sorted(files - {"labels", "weights"})}
            return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size,
                    "candidate_count_all_years": count, "candidate_years": years,
                    "has_candidate_ids": "candidate_ids" in files,
                    "has_groups": "groups" in files,
                    "has_stable_node_ids": bool(files & {"node_ids", "station_ids",
                                                           "node_names", "station_names"}),
                    "non_supervision_schema": safe_schema,
                    "supervision_arrays_present_but_not_read":
                        sorted(files & {"labels", "weights"})}
    except Exception as error:
        return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size,
                "read_error": f"{type(error).__name__}: {error}"}


def limited_files(root, name, max_depth):
    for path in root.rglob(name):
        try:
            depth = len(path.relative_to(root).parts) - 1
        except ValueError:
            continue
        if depth <= max_depth and path.is_file() and not path.is_symlink():
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", type=Path, required=True,
                        help="Repeat for explicit server directories; no root is selected automatically")
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = [path.expanduser().resolve() for path in args.root]
    if any(not path.is_dir() for path in roots):
        parser.error("Every --root must be an existing directory")
    runs, protocols, datasets = [], [], []
    for root in roots:
        runs.extend(run_record(path) for path in limited_files(root, "RUN.json", args.max_depth))
        protocols.extend(protocol_record(path) for path in limited_files(root, "PROTOCOL.json",
                                                                         args.max_depth))
        datasets.extend(npz_record(path) for path in limited_files(root, "*.npz", args.max_depth))
    result = {
        "status": "INVENTORY_ONLY_REQUIRES_AUTHOR_SELECTION",
        "roots": [str(path) for path in roots], "max_depth": args.max_depth,
        "labels_or_weights_read": False,
        "formal_run_candidates": sorted(runs, key=lambda row: row["run_json"]),
        "unified_protocol_candidates": sorted(protocols, key=lambda row: row["protocol_json"]),
        "npz_candidates": sorted(datasets, key=lambda row: row["path"]),
        "next_step": ("Select the exact formal run and target files by locked hash and manuscript "
                      "identity; do not select solely from directory names."),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("SERVER_ARTIFACT_INVENTORY_COMPLETE", args.output)


if __name__ == "__main__":
    main()
