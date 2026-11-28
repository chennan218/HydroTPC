#!/usr/bin/env python3
"""Profile a locked HydroTPC neural checkpoint without reading target supervision."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path, device, torch):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sync(device):
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", default="hydrotpc")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target", type=Path,
                        help="Explicit frozen target NPZ when it is not retained in evidence/source/data")
    parser.add_argument("--removal", type=float, default=0.7)
    parser.add_argument("--mask-seed", type=int)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import torch
    except ImportError as error:
        raise SystemExit("PyTorch is required; activate the formal server environment") from error
    require(args.repeat >= 10 and args.warmup >= 1, "Use at least 10 repeats and one warm-up")
    require(0 <= args.removal < 1, "--removal must be in [0,1)")
    run = args.run.resolve()
    snapshot = run / "evidence" / "source"
    require((snapshot / "hydro_tpc").is_dir(), "Run lacks its frozen evidence/source snapshot")
    current_root = Path(__file__).resolve().parents[1]

    def clear_hydrotpc_modules():
        for name in list(sys.modules):
            if name == "hydro_tpc" or name.startswith("hydro_tpc."):
                del sys.modules[name]

    if args.model == "graphgps":
        # The archived 2026-11-07 snapshot contains an obsolete simplified GPS
        # class whose state keys do not match the locked formal checkpoint.  Use
        # the public audited GraphGPS adapter from the current repository, but
        # accept its timing only after exact checkpoint-key loading and locked-
        # logit replay below.
        sys.path.insert(0, str(current_root))
        clear_hydrotpc_modules()
        from hydro_tpc.data import validation_view
        from hydro_tpc.models import build
        from hydro_tpc.target import load_features
        builder_identity = ("current public audited hydro_tpc.models.build(graphgps); "
                            "validated against locked checkpoint keys and target logits")
        target_loader_identity = "current project hydro_tpc.target.load_features"
    else:
        # Import the exact code snapshot bundled with the run.  This is required
        # for legacy runs whose method key was 'v5' before the public name became
        # 'hydrotpc'.
        sys.path.insert(0, str(snapshot))
        clear_hydrotpc_modules()
        from hydro_tpc.data import validation_view
        try:
            from hydro_tpc.models import build
            from hydro_tpc.target import load_features
            builder_identity = "snapshot hydro_tpc.models.build"
            target_loader_identity = "snapshot hydro_tpc.target.load_features"
        except ModuleNotFoundError:
            # The frozen 2026-11-07 snapshot predates models.py and target.py.
            # Reconstruct the registered architecture from its original module,
            # while loading target features through the current label-free
            # loader. The latter excludes labels/weights and uses the frozen
            # source-only center/scale stored in COMPLETE.json.
            from hydro_tpc.modern_baselines import build_modern
            from hydro_tpc.rebuild_model import HydroRebuild

            def build(name, parameters):
                if name == "v5":
                    return HydroRebuild("hydro_rebuild_full", parameters)
                if name == "graphgps":
                    return build_modern("graphgps", parameters)
                raise ValueError("Legacy profiler supports only v5 and graphgps: " + name)

            target_module_path = current_root / "hydro_tpc" / "target.py"
            target_spec = importlib.util.spec_from_file_location(
                "hydrotpc_cg_label_free_target_loader", target_module_path)
            require(target_spec is not None and target_spec.loader is not None,
                    "Cannot load the current label-free target feature module")
            target_module = importlib.util.module_from_spec(target_spec)
            target_spec.loader.exec_module(target_module)
            load_features = target_module.load_features
            builder_identity = "legacy frozen HydroRebuild(hydro_rebuild_full) for v5"
            target_loader_identity = ("current project hydro_tpc.target.load_features; labels and "
                                      "weights excluded; frozen source normalization")
    cfg = read_json(run / "RUN.json")
    require(cfg["protocol"] == "four_source_external", "Unsupported run protocol")
    require(args.model != "wlks", "WLKS is not a neural forward pass")
    device = torch.device(args.device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable")
    folder = run / args.model / f"seed{args.seed}"
    checkpoint = folder / "selected.pt"
    complete_path = folder / "COMPLETE.json"
    require(checkpoint.is_file() and complete_path.is_file(), "Locked checkpoint is incomplete")
    complete = read_json(complete_path)
    record = read_json(run / "SELECTION_RECORD.json")
    key = f"{args.model}/{args.seed}"
    checkpoint_sha = sha256(checkpoint)
    require(record[key] == checkpoint_sha, "Checkpoint differs from selection lock")
    require(complete["checkpoint_sha256"] == checkpoint_sha,
            "Checkpoint differs from COMPLETE.json")

    target = cfg["holdout"]
    if args.target is not None:
        target_path = args.target.expanduser().resolve()
    else:
        candidates = [snapshot / "data" / f"{target}.npz",
                      Path(cfg.get("workspace", "")) / "data" / f"{target}.npz",
                      Path(__file__).resolve().parents[1] / "data" / f"{target}.npz"]
        target_path = next((path for path in candidates if path.is_file()), candidates[0])
    require(target_path.is_file(), f"Frozen target NPZ is missing: {target_path}")
    expected = cfg["data_sha256"][f"data/{target}.npz"]
    require(sha256(target_path) == expected, "Target checksum mismatch")
    audit = complete["source_audit"]
    require(audit["holdout_not_opened"] == target, "Checkpoint was not trained with target held out")
    graph = load_features(target_path, target, audit["center"], audit["scale"], device)
    require("labels" not in graph and "weights" not in graph, "Target supervision reached profiler")

    saved = load_checkpoint(checkpoint, device, torch)
    model = build(args.model, cfg["config"]).to(device)
    incompatibility = model.load_state_dict(saved["model"], strict=False)
    missing = set(incompatibility.missing_keys)
    unexpected = set(incompatibility.unexpected_keys)
    allowed_structure_buffers = {"source_structure_center", "source_structure_scale",
                                 "source_structure_fitted"}
    require(not missing, f"Checkpoint lacks model states: {sorted(missing)}")
    if unexpected:
        require(args.model == "v5" and unexpected == allowed_structure_buffers,
                f"Unapproved checkpoint states: {sorted(unexpected)}")
        normalization = complete.get("normalization")
        require(normalization is not None, "Structure buffers lack COMPLETE normalization audit")
        center = saved["model"]["source_structure_center"].detach().cpu().numpy()
        scale = saved["model"]["source_structure_scale"].detach().cpu().numpy()
        fitted = bool(saved["model"]["source_structure_fitted"].detach().cpu())
        require(fitted and np.allclose(center, normalization["center"], rtol=0, atol=1e-7)
                and np.allclose(scale, normalization["scale"], rtol=0, atol=1e-7),
                "Checkpoint structure buffers differ from COMPLETE normalization audit")
        state_compatibility = {
            "status": "PASS",
            "legacy_nontrainable_buffers_verified_then_excluded": sorted(unexpected),
            "reason": ("The frozen legacy inference class has no buffer registration; the three "
                       "states contain audited source-only normalization and are not trainable "
                       "parameters or inputs to its raw-view forward pass."),
        }
    else:
        state_compatibility = {"status": "PASS", "strict_key_match": True}
    model.eval()
    mask_seed = (args.mask_seed if args.mask_seed is not None
                 else int(cfg["config"]["reserved_mask_seeds"][0]))
    view = validation_view(graph, "station", args.removal, mask_seed)
    prepared = model.prepare(view)

    def forward_only():
        with torch.no_grad():
            return model(prepared)["logits"]

    def prepare_and_forward():
        with torch.no_grad():
            return model(model.prepare(view))["logits"]

    # Refuse to benchmark a reconstructed execution path unless it reproduces
    # the already locked target logits for this exact view.
    prediction_path = folder / "TARGET_PREDICTIONS.npz"
    prediction_lock = read_json(run / "PREDICTION_LOCK.json")
    require(prediction_lock["prediction_sha256"][key] == sha256(prediction_path),
            "Prediction file differs from PREDICTION_LOCK.json")
    with np.load(prediction_path, allow_pickle=False) as locked:
        modes = locked["modes"].astype(str)
        matches = np.flatnonzero((modes == "station")
                                 & np.isclose(locked["removals"].astype(float), args.removal)
                                 & (locked["mask_seeds"].astype(int) == mask_seed))
        require(len(matches) == 1, "Locked prediction view is missing or duplicated")
        case_index = int(matches[0])
        require(np.array_equal(locked["candidate_ids"].astype(str),
                               np.asarray(view["candidate_ids"]).astype(str)),
                "Candidate order differs from locked prediction")
        locked_logits = np.asarray(locked["logits"][case_index], dtype=float)
    probe_logits = forward_only().detach().cpu().numpy().astype(float)
    max_abs_error = float(np.max(np.abs(probe_logits - locked_logits)))
    # CUDA kernels can differ by a few ULPs across otherwise equivalent replay
    # paths.  A 1e-5 absolute tolerance remains far below reported-score
    # precision while avoiding false rejection of ~2e-6 logit drift.
    require(np.allclose(probe_logits, locked_logits, rtol=1e-5, atol=1e-5),
            f"Reconstructed forward does not reproduce locked logits; max error={max_abs_error}")
    replay_audit = {"status": "PASS", "prediction_sha256": sha256(prediction_path),
                    "case_index": case_index, "max_absolute_logit_error": max_abs_error,
                    "rtol": 1e-5, "atol": 1e-5,
                    "tolerance_reason": "CUDA floating-point replay; well below score precision"}

    for _ in range(args.warmup):
        forward_only()
        prepare_and_forward()
    sync(device)

    def measure(function):
        values = []
        for _ in range(args.repeat):
            sync(device)
            started = time.perf_counter_ns()
            output = function()
            sync(device)
            require(len(output) == len(view["candidate_ids"]), "Candidate count changed")
            values.append((time.perf_counter_ns() - started) / 1e6)
        return {
            "repeat": args.repeat,
            "mean_ms": float(statistics.mean(values)),
            "sd_ms": float(statistics.stdev(values)),
            "median_ms": float(statistics.median(values)),
            "p05_ms": percentile(values, 5),
            "p95_ms": percentile(values, 95),
        }

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    end_to_end = measure(prepare_and_forward)
    peak_allocated = (int(torch.cuda.max_memory_allocated(device))
                      if device.type == "cuda" else None)
    peak_reserved = (int(torch.cuda.max_memory_reserved(device))
                     if device.type == "cuda" else None)
    forward = measure(forward_only)
    candidate_count = len(view["candidate_ids"])
    for row in (end_to_end, forward):
        row["candidates_per_second_from_mean"] = candidate_count / (row["mean_ms"] / 1000)

    parameters = list(model.parameters())
    result = {
        "status": "PASS",
        "target_supervision_read": False,
        "lineage": {
            "run": str(run), "model": args.model, "seed": args.seed,
            "checkpoint_sha256": checkpoint_sha,
            "target": target, "target_sha256": expected,
            "target_path": str(target_path),
            "code_snapshot": str(snapshot),
            "model_builder": builder_identity,
            "target_loader": target_loader_identity,
        },
        "workload": {"candidate_count": candidate_count, "mode": "station",
                     "removal": args.removal, "mask_seed": mask_seed,
                     "timing_scope": "one complete target view"},
        "model": {
            "parameters_total": int(sum(p.numel() for p in parameters)),
            "parameters_trainable": int(sum(p.numel() for p in parameters if p.requires_grad)),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "training_seconds_recorded": float(complete["seconds"]),
            "optimizer_updates_recorded": int(complete["trained_steps"]),
            "selected_checkpoint_step": int(complete["selected_step"]),
            "state_compatibility": state_compatibility,
        },
        "locked_prediction_replay": replay_audit,
        "latency": {"prepare_plus_forward": end_to_end, "forward_only": forward},
        "memory": {"cuda_peak_allocated_bytes": peak_allocated,
                   "cuda_peak_reserved_bytes": peak_reserved},
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda"
                            else platform.processor()),
        },
        "interpretation": (
            "Latency is measured after data loading on one frozen target view. "
            "prepare_plus_forward includes structural preparation; forward_only reuses it. "
            "The profiler does not read target labels or weights."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("LOCKED_INFERENCE_PROFILE_COMPLETE", args.output)


if __name__ == "__main__":
    main()
