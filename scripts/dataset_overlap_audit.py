#!/usr/bin/env python3
"""Audit overlap among frozen HydroTPC-compatible NPZ datasets.

The audit never reads labels or weights.  It distinguishes an observed zero
overlap from an overlap field that cannot be compared because stable node IDs
are absent.  This distinction is important when documenting reuse across
manuscripts or external targets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


LABEL_KEYS = {"labels", "weights"}
NODE_ID_KEYS = ("node_ids", "station_ids", "node_names", "station_names")
DATE_KEYS = ("candidate_dates", "dates")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_present(files, names):
    return next((name for name in names if name in files), None)


def normalized_strings(values):
    return np.asarray(values).astype(str)


def load_dataset(spec: str, year: int | None):
    if "=" not in spec:
        raise ValueError(f"Dataset must be NAME=PATH: {spec}")
    name, raw_path = spec.split("=", 1)
    path = Path(raw_path).expanduser().resolve()
    if not name or not path.is_file():
        raise ValueError(f"Invalid dataset specification: {spec}")
    with np.load(path, allow_pickle=False) as source:
        files = set(source.files)
        if not LABEL_KEYS.isdisjoint(files):
            # Presence is recorded, but these arrays are deliberately not opened.
            supervision_present = sorted(LABEL_KEYS & files)
        else:
            supervision_present = []
        if "candidate_ids" not in files:
            raise ValueError(f"{name}: candidate_ids is required")
        count = len(source["candidate_ids"])
        keep = np.ones(count, dtype=bool)
        if year is not None:
            if "candidate_year" not in files:
                raise ValueError(f"{name}: --year requires candidate_year")
            keep = np.asarray(source["candidate_year"]) == year
        candidate_ids = set(normalized_strings(source["candidate_ids"])[keep])
        group_ids = (set(normalized_strings(source["groups"])[keep])
                     if "groups" in files else None)
        date_key = first_present(files, DATE_KEYS)
        dates = set(normalized_strings(source[date_key])[keep]) if date_key else None

        node_key = first_present(files, NODE_ID_KEYS)
        member_signatures = None
        member_status = "not_computable: stable node identifiers are absent"
        if node_key and "candidates" in files:
            node_ids = normalized_strings(source[node_key])
            candidates = np.asarray(source["candidates"])[keep]
            selected_dates = (normalized_strings(source[date_key])[keep]
                              if date_key else np.repeat("", len(candidates)))
            signatures = set()
            for date, members in zip(selected_dates, candidates):
                indices = np.asarray(members, dtype=int)
                indices = indices[indices >= 0]
                if len(indices) and indices.max() >= len(node_ids):
                    raise ValueError(f"{name}: candidate member index exceeds {node_key}")
                signature = str(date) + "|" + "|".join(sorted(node_ids[indices]))
                signatures.add(signature)
            member_signatures = signatures
            member_status = f"computed from {node_key} and {date_key or 'no date field'}"

    return {
        "name": name,
        "path": str(path),
        "sha256": sha256(path),
        "year_filter": year,
        "candidate_count": int(keep.sum()),
        "candidate_ids": candidate_ids,
        "group_ids": group_ids,
        "dates": dates,
        "member_signatures": member_signatures,
        "member_signature_status": member_status,
        "supervision_arrays_present_but_not_read": supervision_present,
    }


def compare_sets(left, right):
    if left is None or right is None:
        return {"status": "not_computable", "intersection": None,
                "union": None, "jaccard": None}
    intersection = len(left & right)
    union = len(left | right)
    return {"status": "computed", "intersection": intersection, "union": union,
            "jaccard": intersection / union if union else None}


def public_record(dataset):
    return {key: value for key, value in dataset.items()
            if key not in {"candidate_ids", "group_ids", "dates", "member_signatures"}}


def audit(datasets):
    pairs = []
    for left, right in combinations(datasets, 2):
        pairs.append({
            "left": left["name"],
            "right": right["name"],
            "candidate_id": compare_sets(left["candidate_ids"], right["candidate_ids"]),
            "overlap_group": compare_sets(left["group_ids"], right["group_ids"]),
            "candidate_date": compare_sets(left["dates"], right["dates"]),
            "dated_member_signature": compare_sets(
                left["member_signatures"], right["member_signatures"]),
        })
    return {
        "status": "PASS",
        "supervision_read": False,
        "interpretation": (
            "Exact ID/group/date intersections are descriptive. A dated member signature is "
            "only computed when both files expose stable node identifiers; not_computable "
            "must not be reported as zero overlap."
        ),
        "datasets": [public_record(dataset) for dataset in datasets],
        "pairwise": pairs,
    }


def write_csv(path, result):
    fields = ["left", "right", "field", "status", "intersection", "union", "jaccard"]
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for pair in result["pairwise"]:
            for field in ("candidate_id", "overlap_group", "candidate_date",
                          "dated_member_signature"):
                writer.writerow({"left": pair["left"], "right": pair["right"],
                                 "field": field, **pair[field]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", required=True, metavar="NAME=PATH",
                        help="Repeat at least twice")
    parser.add_argument("--year", type=int, default=2015,
                        help="Candidate year to compare; use --all-years to disable")
    parser.add_argument("--all-years", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if len(args.dataset) < 2:
        parser.error("At least two --dataset arguments are required")
    datasets = [load_dataset(spec, None if args.all_years else args.year)
                for spec in args.dataset]
    names = [dataset["name"] for dataset in datasets]
    if len(names) != len(set(names)):
        parser.error("Dataset names must be unique")
    result = audit(datasets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.csv, result)
    print("DATASET_OVERLAP_AUDIT_COMPLETE", args.output)


if __name__ == "__main__":
    main()
