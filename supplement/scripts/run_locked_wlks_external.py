#!/usr/bin/env python3
"""Run frozen WLKS checkpoints on one external target with a prediction lock.

The ``predict`` action never opens target labels or weights.  The ``score``
action first verifies a complete ten-seed prediction lock and only then opens
the frozen target labels once.  No model fitting or target threshold refitting
is performed by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np


EXPECTED_SEEDS = [42, 142, 242, 342, 442, 542, 642, 742, 842, 942]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def one_target(protocol: dict) -> tuple[str, dict]:
    targets = protocol.get("targets", {})
    if len(targets) != 1:
        raise ValueError(f"Expected exactly one frozen external target, got {len(targets)}")
    alias, record = next(iter(targets.items()))
    return alias, record


def inferred_run_root(protocol: dict) -> Path:
    graphgps = Path(protocol["experts"][str(EXPECTED_SEEDS[0])]["graphgps"]["path"])
    if graphgps.name != "selected.pt" or graphgps.parent.name != f"seed{EXPECTED_SEEDS[0]}":
        raise ValueError(f"Cannot infer frozen source-run root from {graphgps}")
    return graphgps.parents[2]


def paths_for_seed(wlks_root: Path, seed: int) -> tuple[Path, Path]:
    folder = wlks_root / f"seed{seed}"
    return folder / "selected.pt", folder / "COMPLETE.json"


def source_selection_record(run_root: Path) -> dict:
    path = run_root / "SELECTION_RECORD.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. The original source-only selection record is required "
            "to prove that WLKS checkpoints were frozen before this target run."
        )
    return read_json(path)


def check_inputs(protocol_path: Path, wlks_root_override: Path | None) -> dict:
    protocol = read_json(protocol_path)
    if protocol.get("seeds") != EXPECTED_SEEDS:
        raise ValueError("The formal ten-seed protocol changed")
    alias, target_record = one_target(protocol)
    target = Path(target_record["path"])
    if not target.is_file():
        raise FileNotFoundError(f"Missing frozen external target: {target}")
    if sha256(target) != target_record["sha256"]:
        raise ValueError(f"Frozen target hash mismatch: {target}")

    run_root = inferred_run_root(protocol)
    wlks_root = (wlks_root_override.resolve() if wlks_root_override else run_root / "wlks")
    selection = source_selection_record(run_root)
    checkpoints = {}
    for seed in EXPECTED_SEEDS:
        checkpoint, metadata = paths_for_seed(wlks_root, seed)
        if not checkpoint.is_file() or not metadata.is_file():
            raise FileNotFoundError(f"Missing frozen WLKS checkpoint or metadata for seed {seed}: {checkpoint}")
        digest = sha256(checkpoint)
        expected = selection.get(f"wlks/{seed}")
        if expected != digest:
            raise ValueError(
                f"WLKS seed {seed} is not the source-only selected checkpoint: "
                f"record={expected}, actual={digest}"
            )
        complete = read_json(metadata)
        if complete.get("checkpoint_sha256") != digest:
            raise ValueError(f"WLKS COMPLETE.json hash mismatch at seed {seed}")
        audit = complete.get("source_audit", {})
        if len(audit.get("source_basins", [])) != 4:
            raise ValueError(f"WLKS seed {seed} did not use the four-source protocol")
        checkpoints[str(seed)] = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": digest,
            "metadata": str(metadata),
            "metadata_sha256": sha256(metadata),
        }
    return {
        "protocol": protocol,
        "target_alias": alias,
        "target": target,
        "target_record": target_record,
        "run_root": run_root,
        "wlks_root": wlks_root,
        "checkpoints": checkpoints,
    }


def thresholds_from_source(profile: dict, target: str, config: dict) -> dict[tuple[str, float], float]:
    bank: dict[tuple[str, float], list[float]] = {}
    for row in profile["rows"]:
        if row["basin"] == target:
            raise ValueError("Target threshold leakage in source profile")
        key = (str(row["mode"]), float(row["removal"]))
        bank.setdefault(key, []).append(float(row["threshold_logit"]))
    result = {}
    for mode, removal in [("clean", 0.0)] + [("station", float(r)) for r in config["selection_removals"]]:
        values = bank.get((mode, removal), [])
        expected = 4 * (1 if mode == "clean" else len(config["selection_mask_seeds"]))
        if len(values) != expected:
            raise ValueError(
                f"Expected {expected} source thresholds for {(mode, removal)}, got {len(values)}"
            )
        result[(mode, removal)] = float(statistics.median(values))
    return result


def predict_one(context: dict, project: Path, output: Path, seed: int) -> dict:
    import torch

    sys.path.insert(0, str(project))
    from hydro_tpc import common
    from hydro_tpc.baselines.wlks import OfficialWLKS
    from hydro_tpc.data import validation_view
    from hydro_tpc.target import load_features

    protocol = context["protocol"]
    config = protocol["config"]
    target_name = context["target_record"]["target"]
    target_path = context["target"]
    item = context["checkpoints"][str(seed)]
    checkpoint = Path(item["checkpoint"])
    metadata = Path(item["metadata"])
    trained = read_json(metadata)
    audit = trained["source_audit"]
    if set(audit["source_basins"]) != set(protocol["source_basins"]):
        raise ValueError(f"Source basins differ at seed {seed}")

    folder = output / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "TARGET_PREDICTIONS.npz"
    record_path = folder / "PREDICTED.json"
    if record_path.exists():
        old = read_json(record_path)
        if (
            not destination.is_file()
            or sha256(destination) != old["prediction_sha256"]
            or old["checkpoint_sha256"] != item["checkpoint_sha256"]
            or old["target_sha256"] != context["target_record"]["sha256"]
        ):
            raise ValueError(f"Existing seed {seed} prediction record changed")
        print("WLKS_SKIP_PREDICTED", target_name, seed, flush=True)
        return old

    device = torch.device("cpu")
    common.seed(seed)
    graph = load_features(target_path, target_name, audit["center"], audit["scale"], device)
    if "labels" in graph or "weights" in graph or bool(graph["train"].any()):
        raise ValueError("Target supervision reached inference")

    saved = common.load(checkpoint, "cpu")
    model = OfficialWLKS(config)
    model.load_state_dict(saved["model"])
    model.eval()
    threshold_bank = thresholds_from_source(trained["profile"], target_name, config)
    cases = [("clean", 0.0, 0)] + [
        ("station", float(removal), int(mask_seed))
        for removal in config["selection_removals"]
        for mask_seed in config["reserved_mask_seeds"]
    ]
    if len(cases) != 5:
        raise ValueError("Expected clean plus four reserved station-missing views")

    logits, thresholds, candidate_ids = [], [], None
    with torch.no_grad():
        for mode, removal, mask_seed in cases:
            view = validation_view(graph, "station", removal, mask_seed)
            values = model(model.prepare(view))["logits"].detach().cpu().numpy().astype(np.float64)
            ids = np.asarray(view["candidate_ids"], dtype=str)
            if candidate_ids is None:
                candidate_ids = ids
            if not np.array_equal(ids, candidate_ids) or not np.isfinite(values).all():
                raise ValueError(f"Candidate order or WLKS logits changed at seed {seed}")
            logits.append(values)
            thresholds.append(threshold_bank[(mode, removal)])

    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            candidate_ids=candidate_ids,
            logits=np.stack(logits),
            thresholds=np.asarray(thresholds),
            modes=np.asarray([x[0] for x in cases]),
            removals=np.asarray([x[1] for x in cases]),
            mask_seeds=np.asarray([x[2] for x in cases]),
        )
    temporary.replace(destination)
    record = {
        "model": "WLKS",
        "seed": seed,
        "target": target_name,
        "prediction_sha256": sha256(destination),
        "checkpoint_sha256": item["checkpoint_sha256"],
        "target_sha256": context["target_record"]["sha256"],
        "candidate_count": len(candidate_ids),
        "case_count": len(cases),
        "target_labels_read": False,
        "target_weights_read": False,
        "threshold": "source-only pooled median of four source basins; never target-refitted",
    }
    write_json(record_path, record)
    print("WLKS_PREDICTED_LABEL_FREE", target_name, seed, len(candidate_ids), flush=True)
    return record


def create_prediction_lock(context: dict, output: Path) -> dict:
    target_path = context["target"]
    # Candidate IDs and years are permitted here; labels and weights remain unopened.
    with np.load(target_path, allow_pickle=False) as data:
        expected_ids = np.asarray(data["candidate_ids"][data["candidate_year"] == 2015], dtype=str)
    records = {}
    for seed in EXPECTED_SEEDS:
        folder = output / f"seed{seed}"
        predicted = read_json(folder / "PREDICTED.json")
        path = folder / "TARGET_PREDICTIONS.npz"
        checkpoint = context["checkpoints"][str(seed)]
        if predicted["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed before locking seed {seed}")
        if sha256(path) != predicted["prediction_sha256"]:
            raise ValueError(f"Prediction changed before locking seed {seed}")
        if predicted["target_labels_read"] or predicted["target_weights_read"]:
            raise ValueError(f"Target supervision was opened before locking seed {seed}")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["candidate_ids"], expected_ids):
                raise ValueError(f"Candidate order differs at seed {seed}")
            if data["logits"].shape != (5, len(expected_ids)) or data["thresholds"].shape != (5,):
                raise ValueError(f"Prediction dimensions differ at seed {seed}")
        records[str(seed)] = predicted["prediction_sha256"]
    lock = {
        "protocol": "frozen_source_wlks_external_target",
        "target": context["target_record"]["target"],
        "target_sha256": context["target_record"]["sha256"],
        "checkpoint_sha256": {
            seed: item["checkpoint_sha256"] for seed, item in context["checkpoints"].items()
        },
        "prediction_sha256": records,
        "candidate_count": len(expected_ids),
        "target_labels_read": False,
        "target_weights_read": False,
        "all_ten_seed_predictions_frozen_before_target_scoring": True,
    }
    path = output / "PREDICTION_LOCK.json"
    if path.exists() and read_json(path) != lock:
        raise ValueError("An earlier WLKS prediction lock differs")
    write_json(path, lock)
    print("WLKS_PREDICTION_LOCKED", len(records), "seeds", flush=True)
    return lock


def score(context: dict, output: Path) -> None:
    from sklearn.metrics import average_precision_score, f1_score

    lock = create_prediction_lock(context, output)
    target_path = context["target"]
    if sha256(target_path) != lock["target_sha256"]:
        raise ValueError("Target changed after prediction lock")
    with np.load(target_path, allow_pickle=False) as data:
        mask = data["candidate_year"] == 2015
        labels = data["labels"][mask].astype(int)
        weights = data["weights"][mask].astype(float)
        groups = data["groups"][mask]
        candidate_ids = np.asarray(data["candidate_ids"][mask], dtype=str)
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid frozen target labels or weights")

    rows = []
    for seed in EXPECTED_SEEDS:
        path = output / f"seed{seed}" / "TARGET_PREDICTIONS.npz"
        if sha256(path) != lock["prediction_sha256"][str(seed)]:
            raise ValueError(f"Prediction changed after lock at seed {seed}")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["candidate_ids"], candidate_ids):
                raise ValueError(f"Candidate order differs during scoring at seed {seed}")
            for index in range(5):
                z = data["logits"][index]
                threshold = float(data["thresholds"][index])
                rows.append({
                    "seed": seed,
                    "mode": str(data["modes"][index]),
                    "removal": float(data["removals"][index]),
                    "mask_seed": int(data["mask_seeds"][index]),
                    "macro_f1": float(f1_score(
                        labels, z >= threshold, average="macro", sample_weight=weights, zero_division=0
                    )),
                    "ap_raw_logit": float(average_precision_score(labels, z, sample_weight=weights)),
                    "threshold_logit": threshold,
                    "threshold_refitted": False,
                })

    summary = {}
    for metric in ("macro_f1", "ap_raw_logit"):
        masked = {
            str(seed): 100.0 * statistics.mean(
                row[metric] for row in rows if row["seed"] == seed and row["mode"] == "station"
            )
            for seed in EXPECTED_SEEDS
        }
        clean = {
            str(seed): 100.0 * next(
                row[metric] for row in rows if row["seed"] == seed and row["mode"] == "clean"
            )
            for seed in EXPECTED_SEEDS
        }
        summary[metric] = {
            "masked_by_seed_percent": masked,
            "masked_mean_percent": statistics.mean(masked.values()),
            "masked_seed_sd_percent": statistics.stdev(masked.values()),
            "clean_by_seed_percent": clean,
            "clean_mean_percent": statistics.mean(clean.values()),
            "clean_seed_sd_percent": statistics.stdev(clean.values()),
        }

    report = {
        "analysis": "Frozen source-selected WLKS on one external target",
        "target": context["target_record"]["target"],
        "target_sha256": lock["target_sha256"],
        "source_basins": context["protocol"]["source_basins"],
        "formal_seeds": EXPECTED_SEEDS,
        "prediction_lock_sha256": sha256(output / "PREDICTION_LOCK.json"),
        "controls": {
            "candidate_count": len(labels),
            "positive_count": int((labels == 1).sum()),
            "negative_count": int((labels == 0).sum()),
            "distinct_group_count": len(set(map(str, groups))),
            "weighted_positive_prevalence_percent": 100.0 * float(weights[labels == 1].sum() / weights.sum()),
        },
        "summary": summary,
        "rows": rows,
        "target_labels_used_for_training": False,
        "target_labels_used_for_selection": False,
        "target_threshold_refitted": False,
        "model_updated": False,
    }
    write_json(output / "WLKS_EXTERNAL_REPORT.json", report)
    lines = [
        "# Frozen WLKS external-target result",
        "",
        f"Target: `{report['target']}`; ten source-selected checkpoints; no target refitting.",
        "",
        "| Model | Masked Macro-F1 mean+-SD (%) | Masked AP mean+-SD (%) | Clean Macro-F1 mean+-SD (%) | Clean AP mean+-SD (%) |",
        "|---|---:|---:|---:|---:|",
        "| WLKS | {fm:.3f}+-{fs:.3f} | {am:.3f}+-{ass:.3f} | {fcm:.3f}+-{fcs:.3f} | {acm:.3f}+-{acs:.3f} |".format(
            fm=summary["macro_f1"]["masked_mean_percent"],
            fs=summary["macro_f1"]["masked_seed_sd_percent"],
            am=summary["ap_raw_logit"]["masked_mean_percent"],
            ass=summary["ap_raw_logit"]["masked_seed_sd_percent"],
            fcm=summary["macro_f1"]["clean_mean_percent"],
            fcs=summary["macro_f1"]["clean_seed_sd_percent"],
            acm=summary["ap_raw_logit"]["clean_mean_percent"],
            acs=summary["ap_raw_logit"]["clean_seed_sd_percent"],
        ),
    ]
    (output / "WLKS_EXTERNAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("WLKS_EXTERNAL_SCORE_COMPLETE", output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "predict", "score"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wlks-root", type=Path)
    args = parser.parse_args()

    project = args.project.resolve(strict=True)
    protocol_path = args.protocol.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    context = check_inputs(protocol_path, args.wlks_root)
    write_json(output / "PREFLIGHT.json", {
        "status": "PASS",
        "protocol": str(protocol_path),
        "protocol_sha256": sha256(protocol_path),
        "target": context["target_record"],
        "wlks_root": str(context["wlks_root"]),
        "checkpoints": context["checkpoints"],
        "no_training": True,
        "target_threshold_refit": False,
    })
    print("WLKS_EXTERNAL_PREFLIGHT_PASS", context["target_record"]["target"], flush=True)
    if args.action == "preflight":
        return
    if args.action == "predict":
        for seed in EXPECTED_SEEDS:
            predict_one(context, project, output, seed)
        create_prediction_lock(context, output)
        return
    score(context, output)


if __name__ == "__main__":
    main()
