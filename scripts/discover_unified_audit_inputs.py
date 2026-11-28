#!/usr/bin/env python3
"""Locate a hash-matched unified target run without reading target supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TOP_LEVEL = (
    "COUNT_PRESERVING_THRESHOLDS.json",
    "COUNT_PRESERVING_CALIBRATION_REPORT.json",
    "SOURCE_CONSISTENCY_DECISION.json",
    "SOURCE_CONSISTENCY_GUARD_REPORT.json",
    "SCALE_AWARE_ROUTE_DECISION.json",
    "SCALE_AWARE_ROUTING_REPORT.json",
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(protocol_path, target_key, target_sha):
    root = protocol_path.parent.resolve()
    try:
        protocol = read(protocol_path)
    except Exception as error:
        return {"run_root": str(root), "usable": False,
                "read_error": f"{type(error).__name__}: {error}"}
    target = protocol.get("targets", {}).get(target_key)
    if not target or target.get("sha256") != target_sha:
        return None
    seeds = protocol.get("seeds", [])
    protocol_sha = sha(protocol_path)
    direct_missing = [name for name in TOP_LEVEL if not (root / name).is_file()]
    prediction_missing = []
    replay_missing = []
    for seed in seeds:
        folder = root / f"seed{seed}"
        target_folder = folder / target_key
        for name in ("PREDICTIONS.npz", "PREDICTION_LOCK.json"):
            if not (target_folder / name).is_file():
                prediction_missing.append(f"seed{seed}/{target_key}/{name}")
        selection = folder / "SOURCE_SELECTION.json"
        adapter = folder / "selected_adapter.pt"
        if not selection.is_file():
            replay_missing.append(f"seed{seed}/SOURCE_SELECTION.json")
        if not adapter.is_file():
            replay_missing.append(f"seed{seed}/selected_adapter.pt")
        if selection.is_file() and adapter.is_file():
            try:
                selected = read(selection)
                if selected.get("protocol_sha256") != protocol_sha:
                    replay_missing.append(f"seed{seed}/SOURCE_SELECTION.protocol_sha256")
                if selected.get("adapter_sha256") != sha(adapter):
                    replay_missing.append(f"seed{seed}/selected_adapter.sha256")
            except Exception as error:
                replay_missing.append(f"seed{seed}/SOURCE_SELECTION:{type(error).__name__}")
    source_dir = Path(protocol.get("source_dir", ""))
    if not source_dir.is_dir():
        replay_missing.append("protocol.source_dir")
    target_path = Path(target.get("path", ""))
    if not target_path.is_file():
        replay_missing.append("protocol.target.path")
    elif sha(target_path) != target_sha:
        replay_missing.append("protocol.target.sha256")
    for seed in seeds:
        for model, info in protocol.get("experts", {}).get(str(seed), {}).items():
            if not Path(info.get("path", "")).is_file():
                replay_missing.append(f"expert:{model}/{seed}/checkpoint")
            if not Path(info.get("meta", "")).is_file():
                replay_missing.append(f"expert:{model}/{seed}/metadata")
    reference_report = root / "SCALE_AWARE_ROUTING_REPORT.json"
    if not reference_report.is_file():
        replay_missing.append("SCALE_AWARE_ROUTING_REPORT.json")
    direct_ready = not direct_missing and not prediction_missing
    replay_ready = not replay_missing
    return {
        "run_root": str(root), "protocol_sha256": protocol_sha,
        "seeds": seeds, "target_path": str(target_path),
        "prediction_seal_present": (root / "PREDICTIONS_LOCKED.json").is_file(),
        "direct_locked_audit_ready": direct_ready,
        "frozen_prediction_replay_ready": replay_ready,
        "direct_missing": direct_missing + prediction_missing,
        "replay_missing": sorted(set(replay_missing)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True, type=Path)
    parser.add_argument("--target-key", required=True)
    parser.add_argument("--target-sha256", required=True)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = []
    for search_root in args.root:
        search_root = search_root.expanduser().resolve()
        if not search_root.is_dir():
            continue
        for path in search_root.rglob("PROTOCOL.json"):
            if len(path.relative_to(search_root).parts) - 1 > args.max_depth:
                continue
            item = record(path, args.target_key, args.target_sha256)
            if item is not None:
                candidates.append(item)
    direct = [row for row in candidates if row.get("direct_locked_audit_ready")]
    replay = [row for row in candidates if row.get("frozen_prediction_replay_ready")]
    selected = direct[0] if direct else replay[0] if replay else None
    result = {
        "status": "READY" if selected else "BLOCKED",
        "target_key": args.target_key, "target_sha256": args.target_sha256,
        "labels_or_weights_read": False,
        "selected_mode": ("direct_locked_audit" if selected in direct else
                          "frozen_prediction_replay" if selected else None),
        "selected_run_root": selected["run_root"] if selected else None,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        previous = read(args.output)
        if previous != result:
            raise ValueError(f"Discovery result changed: {args.output}")
    else:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                          allow_nan=False) + "\n", encoding="utf-8")
    print("UNIFIED_AUDIT_INPUT_DISCOVERY", result["status"],
          result["selected_mode"], result["selected_run_root"])


if __name__ == "__main__":
    main()
