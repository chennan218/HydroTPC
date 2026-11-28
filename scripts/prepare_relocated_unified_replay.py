#!/usr/bin/env python3
"""Relocate a frozen unified run and restore source selections from its formal report.

This utility never trains or scores a target.  It verifies every frozen adapter,
expert checkpoint and expert metadata file before writing a replay-only protocol.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoded(record):
    return (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content, f"Existing replay input differs: {path}")
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--target-key", required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()

    source_run = args.source_run.resolve()
    output = args.output_run.resolve()
    target_path = args.target.resolve()
    source_dir = args.source_dir.resolve()
    protocol_path = source_run / "PROTOCOL.json"
    report_path = source_run / "GRAPHGPS_REPRESENTATION_RESIDUAL_REPORT.json"
    require(protocol_path.is_file() and report_path.is_file(), "Frozen protocol/report missing")
    original = read(protocol_path)
    report = read(report_path)
    require(args.target_key in original["targets"], "Target key absent from frozen protocol")
    target = original["targets"][args.target_key]
    require(target_path.is_file() and sha(target_path) == target["sha256"],
            "Relocated target differs from frozen target")
    for name in ("common.py", "models.py", "lobo_target.py", "verify_sources.py"):
        require((source_dir / name).is_file(), f"Relocated frozen source is incomplete: {name}")
    require((source_dir / "hydro_tpc").is_dir(), "Relocated frozen hydro_tpc package missing")

    relocated = copy.deepcopy(original)
    relocated["source_dir"] = str(source_dir)
    relocated["targets"][args.target_key]["path"] = str(target_path)
    for seed in relocated["seeds"]:
        experts = relocated["experts"][str(seed)]
        for model, info in experts.items():
            checkpoint = Path(info["path"])
            require(checkpoint.is_file() and sha(checkpoint) == info["sha256"],
                    f"Frozen expert checkpoint differs: {model}/{seed}")
            original_meta = Path(info["meta"])
            sibling_meta = checkpoint.parent / "COMPLETE.json"
            meta = original_meta if original_meta.is_file() else sibling_meta
            require(meta.is_file() and sha(meta) == info["meta_sha256"],
                    f"Frozen expert metadata cannot be relocated: {model}/{seed}")
            info["meta"] = str(meta.resolve())
    relocated["relocation_replay"] = {
        "purpose": "prediction_only_replay_of_frozen_estimator",
        "training_performed": False,
        "checkpoint_selection_performed": False,
        "target_labels_read": False,
        "target_weights_read": False,
        "original_protocol_sha256": sha(protocol_path),
        "formal_reference_report_sha256": sha(report_path),
        "source_run": str(source_run),
    }
    output.mkdir(parents=True, exist_ok=True)
    relocated_protocol = output / "PROTOCOL.json"
    fixed_bytes(relocated_protocol, encoded(relocated))
    relocated_sha = sha(relocated_protocol)

    embedded = report.get("source_selection", {})
    require(set(embedded) == {str(seed) for seed in relocated["seeds"]},
            "Formal report does not contain all frozen source selections")
    restored = {}
    for seed in relocated["seeds"]:
        key = str(seed)
        selection = copy.deepcopy(embedded[key])
        adapter_source = source_run / f"seed{seed}" / "selected_adapter.pt"
        require(adapter_source.is_file() and
                sha(adapter_source) == selection["adapter_sha256"],
                f"Frozen adapter differs: seed {seed}")
        selection["protocol_sha256"] = relocated_sha
        seed_dir = output / f"seed{seed}"
        selection_path = seed_dir / "SOURCE_SELECTION.json"
        adapter_target = seed_dir / "selected_adapter.pt"
        fixed_bytes(selection_path, encoded(selection))
        if adapter_target.exists():
            require(sha(adapter_target) == selection["adapter_sha256"],
                    f"Existing replay adapter differs: seed {seed}")
        else:
            seed_dir.mkdir(parents=True, exist_ok=True)
            temporary = adapter_target.with_suffix(".pt.tmp")
            shutil.copyfile(adapter_source, temporary)
            require(sha(temporary) == selection["adapter_sha256"],
                    f"Copied replay adapter differs: seed {seed}")
            temporary.replace(adapter_target)
        restored[key] = {
            "selection_sha256": sha(selection_path),
            "adapter_sha256": sha(adapter_target),
        }
    manifest = {
        "status": "RELOCATED_FROZEN_REPLAY_READY",
        "training_performed": False,
        "target_supervision_read": False,
        "original_protocol_sha256": sha(protocol_path),
        "relocated_protocol_sha256": relocated_sha,
        "formal_reference_report_sha256": sha(report_path),
        "target_sha256": sha(target_path),
        "restored_source_selections": restored,
    }
    fixed_bytes(output / "RELOCATION_REPLAY_MANIFEST.json", encoded(manifest))
    print("RELOCATED_FROZEN_REPLAY_READY", output)


if __name__ == "__main__":
    main()
