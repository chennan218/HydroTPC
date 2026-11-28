#!/usr/bin/env python3
"""Prediction-only 0.3/0.8 missingness sensitivity for a frozen unified run."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path
import statistics
import sys

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_json(path, record):
    path = Path(path)
    content = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_text(encoding="utf-8") == content,
                f"Existing sensitivity record differs: {path}")
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def prepare(args):
    formal = args.formal_run.resolve()
    output = args.output.resolve()
    protocol_path = formal / "PROTOCOL.json"
    protocol = read(protocol_path)
    require(args.target_key in protocol["targets"], "Sensitivity target key is absent")
    removals = sorted(set(float(value) for value in args.removals))
    masks = [int(value) for value in args.mask_seeds]
    require(removals == [0.3, 0.8], "This audit is frozen to missingness 0.3 and 0.8")
    require(set(removals).issubset(protocol["config"]["training_removals"]),
            "Sensitivity removals were not part of the frozen training augmentation domain")
    require(masks == protocol["config"]["reserved_mask_seeds"],
            "Sensitivity must reuse the two frozen reserved mask seeds")
    worker = args.worker_program.resolve()
    require(worker.is_file() and
            sha(worker) == protocol["code_sha256"]["run_representation_residual.py"],
            "Worker is not the exact frozen program")
    feature = worker.parent / "feature_branch.py"
    require(feature.is_file() and
            sha(feature) == protocol["code_sha256"]["feature_branch.py"],
            "Feature branch is not the exact frozen program")
    target = protocol["targets"][args.target_key]
    target_path = Path(target["path"])
    require(target_path.is_file() and sha(target_path) == target["sha256"],
            "Frozen sensitivity target differs")
    seeds = {}
    for seed in protocol["seeds"]:
        selection = formal / f"seed{seed}" / "SOURCE_SELECTION.json"
        adapter = formal / f"seed{seed}" / "selected_adapter.pt"
        selected = read(selection)
        require(sha(adapter) == selected["adapter_sha256"],
                f"Frozen adapter differs: seed {seed}")
        seeds[str(seed)] = {"source_selection_sha256": sha(selection),
                            "adapter_sha256": sha(adapter)}
    record = {
        "scope": "Post-hoc missingness sensitivity; prediction-only frozen estimator replay",
        "training_performed": False,
        "checkpoint_selection_performed": False,
        "target_labels_read": False,
        "target_weights_read": False,
        "formal_run": str(formal),
        "formal_protocol_sha256": sha(protocol_path),
        "formal_prediction_lock_sha256": sha(formal / "PREDICTIONS_LOCKED.json"),
        "source_consistency_decision_sha256": sha(formal / "SOURCE_CONSISTENCY_DECISION.json"),
        "target_key": args.target_key, "target": target,
        "seeds": protocol["seeds"], "removals": removals, "mask_seeds": masks,
        "threshold_rule": ("For each seed and missingness rate, compute GraphGPS, HydroTPC and "
                           "structural-residual thresholds on the four frozen 2015 source-validation "
                           "domains using selection mask seeds 202610803/202610804; take the median "
                           "over the eight source views; lock all thresholds before target inference; "
                           "then apply label-free GraphGPS positive-count calibration on the target."),
        "threshold_source": "exact_frozen_source_validation_2015",
        "source_threshold_mask_seeds": protocol["config"]["selection_mask_seeds"],
        "worker_program": str(worker), "worker_program_sha256": sha(worker),
        "feature_branch_sha256": sha(feature),
        "sensitivity_code_sha256": sha(Path(__file__)),
        "frozen_seed_inputs": seeds,
    }
    fixed_json(output / "SENSITIVITY_PROTOCOL.json", record)
    print("MISSINGNESS_SENSITIVITY_PREPARED", output)


def load_frozen_module(path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("frozen_representation_residual", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_worker(args):
    import torch

    output = args.output.resolve()
    sensitivity_path = output / "SENSITIVITY_PROTOCOL.json"
    sensitivity = read(sensitivity_path)
    require(sha(Path(__file__)) == sensitivity["sensitivity_code_sha256"],
            "Sensitivity program changed after protocol freeze")
    formal = Path(sensitivity["formal_run"])
    protocol_path = formal / "PROTOCOL.json"
    require(sha(protocol_path) == sensitivity["formal_protocol_sha256"],
            "Formal replay protocol changed")
    protocol = read(protocol_path)
    seed = int(args.seed)
    require(seed in sensitivity["seeds"], "Unknown source-threshold seed")
    frozen_program = Path(sensitivity["worker_program"])
    require(sha(frozen_program) == sensitivity["worker_program_sha256"] and
            sha(frozen_program.parent / "feature_branch.py") == sensitivity["feature_branch_sha256"],
            "Frozen inference program changed")
    load_frozen_module(frozen_program)
    from feature_branch import FeatureBranch, extract

    source = Path(protocol["source_dir"])
    sys.path.insert(0, str(source))
    import common
    from hydro_tpc.data import load_source_graphs, validation_view
    from metrics import exact_macro_f1
    from models import build
    from verify_sources import verify

    verify()
    config = protocol["config"]
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    common.seed(seed)
    models, metadata = {}, {}
    for name, info in protocol["experts"][str(seed)].items():
        require(sha(Path(info["path"])) == info["sha256"] and
                sha(Path(info["meta"])) == info["meta_sha256"],
                f"Frozen expert differs: {name}/{seed}")
        model = build(name, config).to(device)
        model.load_state_dict(common.load(Path(info["path"]), device)["model"])
        model.requires_grad_(False)
        models[name] = model.eval()
        metadata[name] = read(Path(info["meta"]))
    hydro, gps = models["v5"], models["graphgps"]
    audit_h, audit_g = metadata["v5"]["source_audit"], metadata["graphgps"]["source_audit"]
    require(np.array_equal(audit_h["center"], audit_g["center"]) and
            np.array_equal(audit_h["scale"], audit_g["scale"]),
            "Frozen experts use different input scaling")
    graphs, source_audit = load_source_graphs(source, device, holdout="CN_UPPER_YANGTZE")
    require(set(source_audit["source_basins"]) == set(protocol["source_basins"]) and
            np.array_equal(source_audit["center"], audit_h["center"]) and
            np.array_equal(source_audit["scale"], audit_h["scale"]),
            "Relocated source validation identity differs")
    formal_selection = formal / f"seed{seed}" / "SOURCE_SELECTION.json"
    formal_adapter = formal / f"seed{seed}" / "selected_adapter.pt"
    expected = sensitivity["frozen_seed_inputs"][str(seed)]
    require(sha(formal_selection) == expected["source_selection_sha256"] and
            sha(formal_adapter) == expected["adapter_sha256"],
            "Frozen source selection or adapter differs")
    branch = FeatureBranch(config["hidden"], gps.head).to(device)
    branch.residual.load_state_dict(common.load(formal_adapter, device))
    branch.eval()
    threshold_path = output / f"seed{seed}" / "SOURCE_SENSITIVITY_THRESHOLDS.json"
    identity = {
        "seed": seed, "sensitivity_protocol_sha256": sha(sensitivity_path),
        "formal_source_selection_sha256": sha(formal_selection),
        "adapter_sha256": sha(formal_adapter),
        "source_validation_year": config["source_validation_year"],
        "source_labels_read": True, "target_labels_read": False,
        "target_weights_read": False,
    }
    if threshold_path.exists():
        existing = read(threshold_path)
        require(all(existing.get(key) == value for key, value in identity.items()),
                f"Existing source threshold lock differs: seed {seed}")
        print("REUSED_SOURCE_SENSITIVITY_THRESHOLDS", seed, flush=True)
        return
    cached = {float(removal): [] for removal in sensitivity["removals"]}
    with torch.no_grad():
        for graph in graphs:
            basin = graph["basin"]
            for removal, mask in product(sensitivity["removals"],
                                         sensitivity["source_threshold_mask_seeds"]):
                view = validation_view(graph, "station", removal, mask)
                features = extract(hydro, gps, view)
                y = view["labels"].detach().cpu().numpy().astype(int)
                w = view["weights"].detach().cpu().numpy().astype(float)
                cached[float(removal)].append({
                    "basin": basin, "mask_seed": int(mask),
                    "hydro": features.hydro.cpu(), "gps": features.gps.cpu(),
                    "hydro_logit": features.original_hydro.cpu(),
                    "gps_logit": features.original_gps.cpu(), "y": y, "w": w,
                    "graphgps_threshold": float(exact_macro_f1(
                        y, w, features.original_gps.cpu().numpy())["threshold_logit"]),
                    "hydrotpc_threshold": float(exact_macro_f1(
                        y, w, features.original_hydro.cpu().numpy())["threshold_logit"]),
                })
    thresholds, rows = {}, []
    with torch.no_grad():
        for removal in sensitivity["removals"]:
            views = cached[float(removal)]
            require(len(views) == 4 * len(sensitivity["source_threshold_mask_seeds"]),
                    "Incomplete frozen source sensitivity views")
            graphgps_threshold = statistics.median(row["graphgps_threshold"] for row in views)
            hydrotpc_threshold = statistics.median(row["hydrotpc_threshold"] for row in views)
            residual_thresholds = []
            for row in views:
                h, g, hz, gz = (row[name].to(device)
                                for name in ("hydro", "gps", "hydro_logit", "gps_logit"))
                z = branch(h, g, hz, gz, graphgps_threshold).double().cpu().numpy()
                threshold = float(exact_macro_f1(row["y"], row["w"], z)["threshold_logit"])
                residual_thresholds.append(threshold)
                rows.append({
                    "basin": row["basin"], "removal": float(removal),
                    "mask_seed": row["mask_seed"],
                    "graphgps_threshold": row["graphgps_threshold"],
                    "hydrotpc_threshold": row["hydrotpc_threshold"],
                    "residual_threshold": threshold,
                })
            thresholds[str(removal)] = {
                "graphgps_threshold": float(graphgps_threshold),
                "hydrotpc_threshold": float(hydrotpc_threshold),
                "residual_source_recalibrated_threshold":
                    float(statistics.median(residual_thresholds)),
                "source_view_count": len(views),
            }
    fixed_json(threshold_path, dict(identity, aggregation="median_over_four_sources_and_two_masks",
                                    thresholds=thresholds, rows=rows))
    print("SOURCE_SENSITIVITY_THRESHOLDS_COMPLETE", seed, threshold_path, flush=True)


def source_seal(args):
    output = args.output.resolve()
    protocol_path = output / "SENSITIVITY_PROTOCOL.json"
    protocol = read(protocol_path)
    tasks = {}
    for seed in protocol["seeds"]:
        path = output / f"seed{seed}" / "SOURCE_SENSITIVITY_THRESHOLDS.json"
        item = read(path)
        require(item["sensitivity_protocol_sha256"] == sha(protocol_path) and
                item["source_labels_read"] is True and item["target_labels_read"] is False and
                item["target_weights_read"] is False,
                f"Malformed source sensitivity threshold lock: seed {seed}")
        tasks[str(seed)] = sha(path)
    record = {
        "sensitivity_protocol_sha256": sha(protocol_path),
        "source_labels_read": True, "target_labels_read": False,
        "target_weights_read": False,
        "all_source_thresholds_locked_before_target_inference": True,
        "tasks": tasks,
    }
    fixed_json(output / "SOURCE_SENSITIVITY_THRESHOLDS_LOCKED.json", record)
    print("SOURCE_SENSITIVITY_THRESHOLDS_LOCKED", len(tasks), output)


def worker(args):
    import torch

    output = args.output.resolve()
    sensitivity_path = output / "SENSITIVITY_PROTOCOL.json"
    sensitivity = read(sensitivity_path)
    require(sha(Path(__file__)) == sensitivity["sensitivity_code_sha256"],
            "Sensitivity program changed after protocol freeze")
    formal = Path(sensitivity["formal_run"])
    protocol_path = formal / "PROTOCOL.json"
    require(sha(protocol_path) == sensitivity["formal_protocol_sha256"],
            "Formal replay protocol changed")
    protocol = read(protocol_path)
    seed = int(args.seed)
    require(seed in sensitivity["seeds"], "Unknown sensitivity seed")
    frozen_program = Path(sensitivity["worker_program"])
    require(sha(frozen_program) == sensitivity["worker_program_sha256"] and
            sha(frozen_program.parent / "feature_branch.py") ==
            sensitivity["feature_branch_sha256"], "Frozen inference program changed")
    frozen = load_frozen_module(frozen_program)
    from feature_branch import FeatureBranch, extract

    source = Path(protocol["source_dir"])
    sys.path.insert(0, str(source))
    import common
    from hydro_tpc.data import validation_view
    from lobo_target import load_features
    from models import build
    from verify_sources import verify

    verify()
    config = protocol["config"]
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    common.seed(seed)
    models, metadata = {}, {}
    for name, info in protocol["experts"][str(seed)].items():
        require(sha(Path(info["path"])) == info["sha256"] and
                sha(Path(info["meta"])) == info["meta_sha256"],
                f"Frozen expert differs: {name}/{seed}")
        model = build(name, config).to(device)
        model.load_state_dict(common.load(Path(info["path"]), device)["model"])
        model.requires_grad_(False)
        models[name] = model.eval()
        metadata[name] = read(Path(info["meta"]))
    hydro, gps = models["v5"], models["graphgps"]
    audit_h, audit_g = metadata["v5"]["source_audit"], metadata["graphgps"]["source_audit"]
    require(np.array_equal(audit_h["center"], audit_g["center"]) and
            np.array_equal(audit_h["scale"], audit_g["scale"]),
            "Frozen experts use different input scaling")
    task = output / f"seed{seed}"
    folder = task / sensitivity["target_key"]
    folder.mkdir(parents=True, exist_ok=True)
    formal_selection = formal / f"seed{seed}" / "SOURCE_SELECTION.json"
    formal_adapter = formal / f"seed{seed}" / "selected_adapter.pt"
    expected = sensitivity["frozen_seed_inputs"][str(seed)]
    require(sha(formal_selection) == expected["source_selection_sha256"] and
            sha(formal_adapter) == expected["adapter_sha256"],
            "Frozen source selection or adapter differs")
    selected = read(formal_selection)
    source_seal_path = output / "SOURCE_SENSITIVITY_THRESHOLDS_LOCKED.json"
    source_seal = read(source_seal_path)
    source_threshold_path = task / "SOURCE_SENSITIVITY_THRESHOLDS.json"
    require(source_seal["all_source_thresholds_locked_before_target_inference"] is True and
            source_seal["tasks"][str(seed)] == sha(source_threshold_path),
            "Exact source thresholds were not locked before target inference")
    source_thresholds = read(source_threshold_path)["thresholds"]
    branch = FeatureBranch(config["hidden"], gps.head).to(device)
    branch.residual.load_state_dict(common.load(formal_adapter, device))
    branch.eval()
    target = sensitivity["target"]
    target_path = Path(target["path"])
    prediction = folder / "SENSITIVITY_PREDICTIONS.npz"
    lock_path = folder / "SENSITIVITY_PREDICTION_LOCK.json"
    identity = {
        "seed": seed, "sensitivity_protocol_sha256": sha(sensitivity_path),
        "formal_source_selection_sha256": sha(formal_selection),
        "adapter_sha256": sha(formal_adapter), "target_sha256": target["sha256"],
        "source_sensitivity_threshold_sha256": sha(source_threshold_path),
        "source_threshold_seal_sha256": sha(source_seal_path),
        "target_labels_read": False, "target_weights_read": False,
    }
    if lock_path.exists():
        require(read(lock_path) == dict(identity, prediction_sha256=sha(prediction)),
                f"Existing sensitivity prediction differs: seed {seed}")
        print("REUSED_MISSINGNESS_SENSITIVITY", seed, flush=True)
        return
    graph = load_features(target_path, target["target"], audit_h["center"], audit_h["scale"], device)
    require("labels" not in graph and "weights" not in graph and not bool(graph["train"].any()),
            "Target supervision reached sensitivity prediction")
    cases = list(product(sensitivity["removals"], sensitivity["mask_seeds"]))
    scores, thresholds, threshold_sources, ids = [], [], [], None
    with torch.no_grad():
        for removal, mask in cases:
            exact = source_thresholds[str(removal)]
            gps_threshold = exact["graphgps_threshold"]
            hydro_threshold = exact["hydrotpc_threshold"]
            recalibrated = exact["residual_source_recalibrated_threshold"]
            view = validation_view(graph, "station", removal, mask)
            embedding = extract(hydro, gps, view)
            off = branch(embedding.hydro, embedding.gps, embedding.original_hydro,
                         embedding.original_gps, gps_threshold, enabled=False)
            require(torch.equal(off, embedding.original_gps),
                    "Disabled residual no longer reproduces GraphGPS")
            on = branch(embedding.hydro, embedding.gps, embedding.original_hydro,
                        embedding.original_gps, gps_threshold)
            values = torch.stack([off, on, embedding.original_hydro]).double().cpu().numpy()
            require(np.isfinite(values).all(), "Nonfinite sensitivity prediction")
            if ids is None:
                ids = np.asarray(view["candidate_ids"], dtype=str)
            require(np.array_equal(ids, view["candidate_ids"]), "Candidate order changed")
            scores.append(values)
            thresholds.append([gps_threshold, gps_threshold, hydro_threshold, recalibrated])
            threshold_sources.append(removal)
            print("MISSINGNESS_SENSITIVITY_PREDICTED", seed, removal, mask, len(ids), flush=True)
    temporary = prediction.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, ids=ids, logits=np.stack(scores),
                            thresholds=np.asarray(thresholds), cases=np.asarray(cases),
                            threshold_source_removals=np.asarray(threshold_sources))
    temporary.replace(prediction)
    fixed_json(lock_path, dict(identity, prediction_sha256=sha(prediction)))


def seal(args):
    output = args.output.resolve()
    protocol_path = output / "SENSITIVITY_PROTOCOL.json"
    protocol = read(protocol_path)
    tasks = {}
    for seed in protocol["seeds"]:
        folder = output / f"seed{seed}" / protocol["target_key"]
        prediction = folder / "SENSITIVITY_PREDICTIONS.npz"
        lock_path = folder / "SENSITIVITY_PREDICTION_LOCK.json"
        item = read(lock_path)
        require(item["target_labels_read"] is False and item["target_weights_read"] is False and
                item["prediction_sha256"] == sha(prediction) and
                item["sensitivity_protocol_sha256"] == sha(protocol_path),
                f"Malformed sensitivity prediction lock: seed {seed}")
        tasks[str(seed)] = sha(lock_path)
    record = {
        "sensitivity_protocol_sha256": sha(protocol_path),
        "target_labels_read": False, "target_weights_read": False,
        "all_predictions_frozen_before_target_scoring": True,
        "tasks": tasks,
    }
    fixed_json(output / "SENSITIVITY_PREDICTIONS_LOCKED.json", record)
    print("MISSINGNESS_SENSITIVITY_PREDICTIONS_LOCKED", len(tasks), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "source-worker", "source-seal",
                                           "worker", "seal"))
    parser.add_argument("--formal-run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-program", type=Path)
    parser.add_argument("--target-key", default="yangtze_24")
    parser.add_argument("--removals", nargs="+", type=float, default=[0.3, 0.8])
    parser.add_argument("--mask-seeds", nargs="+", type=int,
                        default=[202610805, 202610806])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.action == "prepare":
        require(args.formal_run is not None and args.worker_program is not None,
                "prepare requires --formal-run and --worker-program")
        prepare(args)
    elif args.action == "source-worker":
        require(args.seed is not None and args.device is not None,
                "source-worker requires --seed and --device")
        source_worker(args)
    elif args.action == "source-seal":
        source_seal(args)
    elif args.action == "worker":
        require(args.seed is not None and args.device is not None,
                "worker requires --seed and --device")
        worker(args)
    else:
        seal(args)


if __name__ == "__main__":
    main()
