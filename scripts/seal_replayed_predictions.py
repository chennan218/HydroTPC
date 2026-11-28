#!/usr/bin/env python3
"""Seal a prediction-only replay after validating every constituent lock."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run.resolve()
    protocol_path = root / "PROTOCOL.json"
    protocol = read(protocol_path)
    tasks = {}
    for key, target in protocol["targets"].items():
        for seed in protocol["seeds"]:
            folder = root / f"seed{seed}" / key
            prediction = folder / "PREDICTIONS.npz"
            lock_path = folder / "PREDICTION_LOCK.json"
            item = read(lock_path)
            require(item.get("target_labels_read") is False,
                    f"Target supervision reached prediction: {key}/{seed}")
            require(item.get("target_sha256") == target["sha256"],
                    f"Target identity differs: {key}/{seed}")
            require(item.get("prediction_sha256") == sha(prediction),
                    f"Prediction checksum differs: {key}/{seed}")
            selection = root / f"seed{seed}" / "SOURCE_SELECTION.json"
            require(item.get("source_selection_sha256") == sha(selection),
                    f"Frozen source selection differs: {key}/{seed}")
            tasks[f"{key}/{seed}"] = sha(lock_path)
    record = {
        "protocol_sha256": sha(protocol_path),
        "target_labels_read": False,
        "target_weights_read": False,
        "all_predictions_frozen_before_target_scoring": True,
        "tasks": tasks,
    }
    content = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output = root / "PREDICTIONS_LOCKED.json"
    if output.exists():
        require(output.read_text(encoding="utf-8") == content,
                "Existing prediction seal differs")
    else:
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(output)
    print("REPLAYED_PREDICTIONS_LOCKED", len(tasks), output)


if __name__ == "__main__":
    main()
