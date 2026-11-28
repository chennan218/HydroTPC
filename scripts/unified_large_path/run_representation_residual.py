"""Train a source-only GraphGPS-anchored HydroTPC representation residual."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "EXTERNAL_REFERENCE.json"
MIDSCALE_REFERENCE = HERE / "MIDSCALE_REFERENCE.json"
OLD_RUN = "external_formal10_20261107_232234_555533"
OLD_PATH = Path("external_200_audited/HydroTPC_V5_ExternalFourSource_20261107/outputs") / OLD_RUN
SEEDS = tuple(range(42, 943, 100))
TAKE = ("GraphGPS_anchor", "HydroTPC_representation_residual", "HydroTPC_frozen_reference")
METRICS = ("macro_f1", "ap")
ORIGINAL_EXPERTS = ("v5", "graphgps")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fixed_bytes(path, content):
    if path.exists():
        require(path.read_bytes() == content, f"Locked file differs: {path}. Use a separate output directory.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)


def lock(path, record):
    fixed_bytes(path, (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def resolve_target(project, name, spec, override):
    target = spec["target"]
    filename = target + ".npz"
    paths = []
    if override is not None:
        paths.append(override)
    else:
        paths.append(project / "data" / filename)
        if name == "midscale_external":
            paths.append(project / "data" / filename)
        elif name == "yangtze_24":
            paths.append(project / "outputs/yangtze_large_network_formal/target" / filename)
        elif name == "liao_external":
            older = "second_basin_frozen_build_20261109"
            suffix = Path(older) / target / filename
            paths.append(project.parent / suffix)
            paths.extend(sorted((project.parent / "archives/HydroTPC_History").glob(f"*/{suffix}")))
    for path in paths:
        if path.is_file() and sha(path) == spec["npz_sha256"]:
            return path.resolve()
    seen = [str(p) for p in paths if p.is_file()]
    if seen:
        raise ValueError(f"{name} exists but is not the frozen evaluation archive: {seen}")
    flag = {"first_external": "--first-npz", "liao_external": "--second-npz",
            "yangtze_24": "--large-npz", "midscale_external": "--midscale-npz"}[name]
    raise FileNotFoundError(f"Could not locate {filename}. Supply {flag} with the original locked target file.")


def prepare(args, project, out):
    references = read(REFERENCE)
    references.update(read(MIDSCALE_REFERENCE))
    overrides = dict(first_external=args.first_npz, liao_external=args.second_npz,
                     yangtze_24=args.large_npz, midscale_external=args.midscale_npz)
    targets = {key: dict(target=references[key]["target"], sha256=references[key]["npz_sha256"],
                        path=str(resolve_target(project, key, references[key], overrides[key])))
               for key in args.targets}
    prior = (args.checkpoint_run or project.parent / OLD_PATH).resolve()
    source = out / "source"
    archive = project / "results/first_basin.tar.gz"
    experts = {}
    with tarfile.open(archive, "r:gz") as historic:
        def entry(relative):
            with historic.extractfile(OLD_RUN + "/" + relative) as stream:
                return stream.read()

        cfg = json.loads(entry("RUN.json"))
        selection = json.loads(entry("SELECTION_RECORD.json"))
        historic_lock = json.loads(entry("PREDICTION_LOCK.json"))
        require(cfg["protocol"] == "four_source_external" and cfg["stage"] == "formal10"
                and cfg["holdout"] == references["first_external"]["target"]
                and selection == historic_lock["checkpoint_sha256"], "First external checkpoint archive differs")
        prefix = OLD_RUN + "/evidence/source/"
        for tar_member in historic:
            if tar_member.isfile() and tar_member.name.startswith(prefix):
                relative = Path(tar_member.name[len(prefix):])
                require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe archive path")
                with historic.extractfile(tar_member) as file:
                    fixed_bytes(source / relative, file.read())
        source_basins = cfg["source_basins"]
        require(len(set(source_basins)) == 4 and not set(source_basins) & {t["target"] for t in targets.values()},
                "Wrong source basins")
        for basin in source_basins:
            relative = Path("data") / (basin + ".npz")
            actual = (project / relative).resolve(strict=True)
            require(sha(actual) == cfg["data_sha256"][relative.as_posix()], f"Source data changed: {basin}")
            link = source / relative
            link.parent.mkdir(exist_ok=True)
            if link.is_symlink():
                require(link.resolve() == actual, f"Source link changed: {link}")
            else:
                link.symlink_to(actual)
        for seed in args.seeds:
            experts[str(seed)] = {}
            for name in ORIGINAL_EXPERTS:
                relative = f"{name}/seed{seed}"
                cp = prior / relative / "selected.pt"
                recorded = entry(relative + "/COMPLETE.json")
                meta = json.loads(recorded)
                expected = selection[f"{name}/{seed}"]
                require(sha(cp) == expected == meta["checkpoint_sha256"]
                        and meta["source_audit"]["holdout_not_opened"] == cfg["holdout"]
                        and set(meta["source_audit"]["source_basins"]) == set(source_basins),
                        f"Frozen expert checkpoint or metadata differs: {relative}")
                staged = out / "experts" / relative / "COMPLETE.json"
                fixed_bytes(staged, recorded)
                experts[str(seed)][name] = dict(path=str(cp), sha256=expected, meta=str(staged),
                                               meta_sha256=sha(staged))
    protocol = dict(checkpoint_archive_sha256=sha(archive), source_dir=str(source),
                    source_basins=source_basins, source_data_sha256={
                        b: cfg["data_sha256"][f"data/{b}.npz"] for b in source_basins},
                    config=cfg["config"], experts=experts, targets=targets, seeds=args.seeds,
                    updates=args.updates, reference_sha256=sha(REFERENCE),
                    code_sha256={p.name: sha(p) for p in (Path(__file__), HERE / "feature_branch.py",
                                                          MIDSCALE_REFERENCE)})
    lock(out / "PROTOCOL.json", protocol)
    return protocol


def threshold_bank(meta, p):
    rows = meta["profile"]["rows"]
    result = {}
    for r in (0., *p["selection_removals"]):
        wanted = [x["threshold_logit"] for x in rows
                  if x["removal"] == r and x["mode"] == ("clean" if r == 0 else "station")]
        expected = 4 * (1 if r == 0 else len(p["selection_mask_seeds"]))
        require(len(wanted) == expected and np.isfinite(wanted).all(), "Original source threshold bank changed")
        result[r] = statistics.median(wanted)
    return result


def weighted_scores(y, w, z, threshold):
    return np.asarray([100 * f1_score(y, z >= threshold, average="macro", sample_weight=w, zero_division=0),
                       100 * average_precision_score(y, z, sample_weight=w)])


def threshold_for(bank, removal):
    """Use the nearest source-validation threshold for training-only mask rates."""
    key = min(bank, key=lambda value: abs(float(value) - float(removal)))
    return bank[key]


def profiles(branch, validation, thresholds, device):
    import torch
    from metrics import exact_macro_f1

    results = []
    source_thresholds = {}
    branch.eval()
    with torch.no_grad():
        for basin, r, mask, h, g, hz, gz, y, w in validation:
            z = branch(h.to(device), g.to(device), hz.to(device), gz.to(device),
                       thresholds[r]).double().cpu().numpy()
            metrics = weighted_scores(y, w, z, thresholds[r])
            results.append(dict(basin=basin, removal=r, mask_seed=mask, macro_f1=float(metrics[0]),
                                ap=float(metrics[1])))
            source_thresholds.setdefault(str(r), []).append(exact_macro_f1(y, w, z)["threshold_logit"])
    missing = [r for r in results if r["removal"]]
    f1 = statistics.mean(r["macro_f1"] for r in missing)
    ap = statistics.mean(r["ap"] for r in missing)
    return dict(rows=results, missing_macro_f1=f1, missing_ap=ap, selection_score=[(f1 + ap) / 2, ap, f1],
                source_recalibrated_thresholds={r: statistics.median(q) for r, q in source_thresholds.items()})


def source_safe(baseline, candidate):
    """Reject checkpoints whose source gain is bought by a metric/basin reversal."""
    if candidate["missing_macro_f1"] + 1e-9 < baseline["missing_macro_f1"]:
        return False
    if candidate["missing_ap"] + 1e-9 < baseline["missing_ap"]:
        return False
    for basin in sorted({row["basin"] for row in baseline["rows"]}):
        before = [row for row in baseline["rows"] if row["basin"] == basin and row["removal"]]
        after = [row for row in candidate["rows"] if row["basin"] == basin and row["removal"]]
        for metric in ("macro_f1", "ap"):
            if statistics.mean(row[metric] for row in after) + 0.35 < statistics.mean(row[metric] for row in before):
                return False
    return True


def caches(hydro, gps, graphs, p):
    from feature_branch import extract
    from hydro_tpc.data import training_view, validation_view

    training_cases = [(0., 0)] + list(product(p["training_removals"], p["training_mask_seeds"]))
    validation_cases = [(0., 0)] + list(product(p["selection_removals"], p["selection_mask_seeds"]))
    train, validation = [], []
    for graph in graphs:
        basin = graph["basin"]
        basin_data = []
        for removal, mask in training_cases:
            view = training_view(graph, "station", removal, mask)
            require(bool(view["train"].all()) and not bool(view["val"].any()), "Invalid training years")
            features = extract(hydro, gps, view)
            basin_data.append((removal, features.hydro.cpu(), features.gps.cpu(),
                               features.original_hydro.cpu(), features.original_gps.cpu(),
                               view["labels"].cpu(), view["weights"].cpu()))
        train.append(basin_data)
        for removal, mask in validation_cases:
            view = validation_view(graph, "station", removal, mask)
            features = extract(hydro, gps, view)
            validation.append((basin, removal, mask, features.hydro.cpu(), features.gps.cpu(),
                               features.original_hydro.cpu(), features.original_gps.cpu(),
                               view["labels"].cpu().numpy().astype(int), view["weights"].cpu().numpy()))
        print("SOURCE_FEATURE_CACHE_READY", basin, len(basin_data), flush=True)
    return train, validation


def train_branch(branch, train_data, validation, p, thresholds, out, updates, device):
    import torch
    import common
    from train import task_loss

    optimizer = torch.optim.AdamW(branch.residual.parameters(), lr=p["learning_rate"],
                                  weight_decay=p["weight_decay"])
    last = out / "last.pt"
    progress = common.load(last, device) if last.is_file() else None
    if progress is None:
        baseline = profiles(branch, validation, thresholds, device)
        initial = next(t for source in train_data for t in source)
        with torch.no_grad():
            _, h, g, hz, gz, _, _ = initial
            h, g, hz, gz = (v.to(device) for v in (h, g, hz, gz))
            require(torch.equal(branch(h, g, hz, gz, 0.),
                                branch(h, g, hz, gz, 0., enabled=False)),
                    "Zero residual differs from the exact GraphGPS anchor")
        best = dict(step=0, validation=baseline, weights={
            k: v.detach().cpu().clone() for k, v in branch.residual.state_dict().items()})
        start = 1
    else:
        branch.residual.load_state_dict(progress["weights"])
        optimizer.load_state_dict(progress["optimizer"])
        baseline, best = progress["baseline"], progress["best"]
        start = progress["step"] + 1
    for step in range(start, updates + 1):
        branch.train()
        optimizer.zero_grad(set_to_none=True)
        risks = []
        for source in train_data:
            clean, masked = source[0], source[1 + (step - 1) % (len(source) - 1)]
            losses = []
            for removal, h, g, hz, gz, y, w in (clean, masked):
                h, g, hz, gz, y, w = (v.to(device) for v in (h, g, hz, gz, y, w))
                threshold = threshold_for(thresholds, removal)
                z = branch(h, g, hz, gz, threshold)
                confidence = branch.confidence(gz, threshold)
                guard = (w * confidence.square() * (z - gz).square()).sum() / w.sum().clamp_min(1.)
                losses.append(task_loss(z, dict(labels=y, weights=w), p) + 0.02 * guard)
            risks.append(torch.stack(losses).mean())
        risks = torch.stack(risks)
        loss = risks.mean() + p["cvar_weight"] * risks.topk(2).values.mean()
        require(bool(torch.isfinite(loss)), "Nonfinite adapter loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(branch.residual.parameters(), p["gradient_clip"])
        require(bool(torch.isfinite(norm)), "Nonfinite adapter gradient")
        optimizer.step()
        if step % p["selection_interval"] == 0 or step == updates:
            validation_result = profiles(branch, validation, thresholds, device)
            if (source_safe(baseline, validation_result)
                    and validation_result["selection_score"] > best["validation"]["selection_score"]):
                best = dict(step=step, validation=validation_result, weights={
                    k: v.detach().cpu().clone() for k, v in branch.residual.state_dict().items()})
            common.save(last, dict(step=step, baseline=baseline, best=best,
                                   weights=branch.residual.state_dict(), optimizer=optimizer.state_dict()))
            print("TRAIN_REPRESENTATION_RESIDUAL", step, float(loss.detach()),
                  validation_result["selection_score"], "source_safe",
                  source_safe(baseline, validation_result), "best_step", best["step"], flush=True)
    return baseline, best


def worker(out, seed, device_name):
    import torch
    from feature_branch import FeatureBranch, extract

    protocol = read(out / "PROTOCOL.json")
    for rel, expected in protocol["code_sha256"].items():
        require(sha(HERE / rel) == expected, f"Program changed: {rel}")
    source = Path(protocol["source_dir"])
    sys.path.insert(0, str(source))
    import common
    from hydro_tpc.data import load_source_graphs, validation_view
    from lobo_target import load_features
    from models import build
    from verify_sources import verify

    verify()
    p = protocol["config"]
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    common.seed(seed)
    task = out / f"seed{seed}"
    task.mkdir(exist_ok=True)
    models, metadata = {}, {}
    for model_name, info in protocol["experts"][str(seed)].items():
        require(sha(Path(info["path"])) == info["sha256"] and sha(Path(info["meta"])) == info["meta_sha256"],
                "Frozen expert changed")
        base = build(model_name, p).to(device)
        base.load_state_dict(common.load(Path(info["path"]), device)["model"])
        base.requires_grad_(False)
        models[model_name] = base.eval()
        metadata[model_name] = read(Path(info["meta"]))
    hydro, gps = (models[k] for k in ORIGINAL_EXPERTS)
    audit_h, audit_g = (metadata[k]["source_audit"] for k in ORIGINAL_EXPERTS)
    require(np.array_equal(audit_h["center"], audit_g["center"]) and np.array_equal(audit_h["scale"], audit_g["scale"]),
            "Original experts use different source input scaling")
    branch = FeatureBranch(p["hidden"], gps.head).to(device)
    hydro_th = threshold_bank(metadata["v5"], p)
    gps_th = threshold_bank(metadata["graphgps"], p)
    result_path = task / "SOURCE_SELECTION.json"
    selected_path = task / "selected_adapter.pt"
    if result_path.exists():
        source_result = read(result_path)
        require(sha(selected_path) == source_result["adapter_sha256"]
                and source_result["protocol_sha256"] == sha(out / "PROTOCOL.json"), "Selected adapter differs")
        branch.residual.load_state_dict(common.load(selected_path, device))
    else:
        for basin, expected in protocol["source_data_sha256"].items():
            require(sha(source / "data" / (basin + ".npz")) == expected, "Frozen source data changed")
        graphs, source_audit = load_source_graphs(source, device, holdout="CN_UPPER_YANGTZE")
        require(set(source_audit["source_basins"]) == set(protocol["source_basins"])
                and np.array_equal(source_audit["center"], audit_h["center"])
                and np.array_equal(source_audit["scale"], audit_h["scale"]), "Wrong source normalization")
        bank, val = caches(hydro, gps, graphs, p)
        del graphs
        baseline, best = train_branch(branch, bank, val, p, gps_th, task, protocol["updates"], device)
        del bank, val
        branch.residual.load_state_dict(best["weights"])
        common.save(selected_path, best["weights"])
        source_result = dict(seed=seed, step=best["step"], off=baseline, on=best["validation"],
                             adapter_sha256=sha(selected_path), protocol_sha256=sha(out / "PROTOCOL.json"))
        lock(result_path, source_result)
    branch.eval()
    with torch.no_grad():
        for key, target in protocol["targets"].items():
            folder = task / key
            folder.mkdir(exist_ok=True)
            path = Path(target["path"])
            require(sha(path) == target["sha256"], "Frozen target data changed")
            prediction = folder / "PREDICTIONS.npz"
            lock_path = folder / "PREDICTION_LOCK.json"
            identity = dict(seed=seed, target_sha256=target["sha256"],
                            source_selection_sha256=sha(result_path), target_labels_read=False)
            if lock_path.exists():
                require(read(lock_path) == dict(identity, prediction_sha256=sha(prediction)),
                        f"Prediction changed: {key}/{seed}")
                print("REUSED_PREDICTIONS", key, seed, flush=True)
                continue
            graph = load_features(path, target["target"], audit_h["center"], audit_h["scale"], device)
            require("labels" not in graph and "weights" not in graph and not bool(graph["train"].any()),
                    "Target supervision reached prediction")
            cases = [(0., 0)] + list(product(p["selection_removals"], p["reserved_mask_seeds"]))
            scores, thresholds, ids = [], [], None
            for removal, mask in cases:
                view = validation_view(graph, "station", removal, mask)
                embedding = extract(hydro, gps, view)
                off = branch(embedding.hydro, embedding.gps, embedding.original_hydro,
                             embedding.original_gps, gps_th[removal], enabled=False)
                require(torch.equal(off, embedding.original_gps),
                        "Disabled branch does not exactly reproduce GraphGPS")
                on = branch(embedding.hydro, embedding.gps, embedding.original_hydro,
                            embedding.original_gps, gps_th[removal])
                z = torch.stack([off, on, embedding.original_hydro]).double().cpu().numpy()
                require(np.isfinite(z).all(), "Nonfinite target adapter output")
                if ids is None:
                    ids = np.asarray(view["candidate_ids"], dtype=str)
                require(np.array_equal(ids, view["candidate_ids"]), "Target candidate order changed")
                scores.append(z)
                thresholds.append([gps_th[removal], gps_th[removal], hydro_th[removal],
                                  source_result["on"]["source_recalibrated_thresholds"][str(removal)]])
                print("REPRESENTATION_RESIDUAL_PREDICTED", key, seed, removal, mask, len(ids), flush=True)
            temporary = prediction.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, ids=ids, logits=np.stack(scores), thresholds=np.asarray(thresholds),
                                    cases=np.asarray(cases))
            temporary.replace(prediction)
            lock(lock_path, dict(identity, prediction_sha256=sha(prediction)))
            del graph, view, embedding


def run_jobs(out, seeds, devices):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")

    def lane(index, name):
        for seed in seeds[index::len(devices)]:
            path = out / f"seed{seed}.log"
            print("REPRESENTATION_RESIDUAL_WORKER_START", seed, name, path, flush=True)
            with path.open("a") as stream:
                subprocess.run([sys.executable, "-u", str(Path(__file__)), "worker",
                                "--out", str(out), "--worker-seed", str(seed), "--device", name],
                               env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            print("REPRESENTATION_RESIDUAL_WORKER_DONE", seed, name, flush=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for result in [pool.submit(lane, i, device) for i, device in enumerate(devices)]:
            result.result()


def seal_predictions(out, protocol):
    """Seal all label-free target predictions without opening labels or weights."""
    paths = {}
    for key, spec in protocol["targets"].items():
        for seed in protocol["seeds"]:
            folder = out / f"seed{seed}" / key
            prediction = folder / "PREDICTIONS.npz"
            record = folder / "PREDICTION_LOCK.json"
            item = read(record)
            require(item["prediction_sha256"] == sha(prediction)
                    and item["target_labels_read"] is False
                    and item["target_sha256"] == spec["sha256"],
                    f"Malformed target prediction lock: {key}/{seed}")
            paths[f"{key}/{seed}"] = sha(record)
    seal = out / "PREDICTIONS_LOCKED.json"
    lock(seal, {"protocol_sha256": sha(out / "PROTOCOL.json"),
                "target_labels_read": False, "target_weights_read": False,
                "all_predictions_frozen_before_target_scoring": True,
                "tasks": paths})
    print("UNIFIED_LARGE_PATH_PREDICTIONS_LOCKED", len(paths), seal, flush=True)
    return seal


def legacy_score_not_used_in_formal_replay(out, protocol):
    require(sha(REFERENCE) == protocol["reference_sha256"], "Historical reference changed")
    paths = {}
    for key, spec in protocol["targets"].items():
        for seed in protocol["seeds"]:
            folder = out / f"seed{seed}" / key
            prediction = folder / "PREDICTIONS.npz"
            record = folder / "PREDICTION_LOCK.json"
            item = read(record)
            require(item["prediction_sha256"] == sha(prediction) and item["target_labels_read"] is False
                    and item["target_sha256"] == spec["sha256"]
                    and item["source_selection_sha256"] == sha(folder.parent / "SOURCE_SELECTION.json"),
                    "Malformed target prediction lock")
            paths[f"{key}/{seed}"] = sha(record)
    seal = out / "PREDICTIONS_LOCKED.json"
    lock(seal, dict(protocol_sha256=sha(out / "PROTOCOL.json"), tasks=paths))
    references = read(REFERENCE)
    p = protocol["config"]
    expected_cases = [(0., 0)] + list(product(p["selection_removals"], p["reserved_mask_seeds"]))
    targets = {}
    for key, spec in protocol["targets"].items():
        path = Path(spec["path"])
        require(sha(path) == spec["sha256"], "Locked target changed")
        with np.load(path, allow_pickle=False) as arrays:
            valid = arrays["candidate_year"] == 2015
            ids = arrays["candidate_ids"][valid].astype(str)
            y, w = arrays["labels"][valid].astype(int), arrays["weights"][valid].astype(float)
        require(np.isin(y, [0, 1]).all() and np.isfinite(w).all() and (w > 0).all(), "Invalid scoring cohort")
        rows = {}
        for seed in protocol["seeds"]:
            folder = out / f"seed{seed}" / key
            lp = folder / "PREDICTION_LOCK.json"
            path = folder / "PREDICTIONS.npz"
            require(sha(lp) == paths[f"{key}/{seed}"] and sha(path) == read(lp)["prediction_sha256"],
                    "Prediction changed before scoring")
            with np.load(path, allow_pickle=False) as saved:
                cases = saved["cases"]
                require(np.array_equal(ids, saved["ids"]) and saved["logits"].shape == (5, 3, len(ids))
                        and saved["thresholds"].shape == (5, 4)
                        and [tuple(row) for row in cases] == expected_cases
                        and np.isfinite(saved["logits"]).all()
                        and np.isfinite(saved["thresholds"]).all(),
                        "Prediction shape, candidates or masks changed")
                z, threshold = saved["logits"], saved["thresholds"]
            rows[str(seed)] = []
            for i, (removal, mask) in enumerate(cases):
                values = {name: dict(zip(METRICS, weighted_scores(y, w, z[i, j], threshold[i, j]).tolist()))
                          for j, name in enumerate(TAKE)}
                values["HydroTPC_representation_residual_source_calibrated"] = dict(
                    zip(METRICS, weighted_scores(y, w, z[i, 1], threshold[i, 3]).tolist()))
                rows[str(seed)].append(dict(removal=float(removal), mask_seed=int(mask), scores=values))
        per_seed = {seed: {name: {metric: statistics.mean(
            row["scores"][name][metric] for row in cases if row["removal"] != 0) for metric in METRICS}
            for name in cases[0]["scores"]} for seed, cases in rows.items()}
        arms = list(next(iter(per_seed.values())))
        means = {name: {metric: statistics.mean(seed[name][metric] for seed in per_seed.values())
                        for metric in METRICS} for name in arms}
        on = TAKE[1]
        deltas = {arm: {metric: means[on][metric] - means[arm][metric] for metric in METRICS}
                  for arm in (TAKE[0], TAKE[2])}
        historical = {arm: {metric: statistics.mean(by_seed[metric][seed] for seed in per_seed)
                            for metric in METRICS}
                      for arm, by_seed in references[key]["historical_missing_by_seed"].items()}
        targets[key] = dict(target=spec["target"], candidates=len(ids), missing_summary_percent=means,
                            original_historical_missing_percent_same_seed_numbers=historical,
                            delta_vs_graphgps_anchor_and_hydrotpc_reference_pp=deltas,
                            missing_per_seed_percent=per_seed,
                            per_seed_and_layout=rows)
        print("REPRESENTATION_RESIDUAL_TARGET_SCORED", key, means, flush=True)
    summary = out / "GRAPHGPS_REPRESENTATION_RESIDUAL_REPORT.json"
    lock(summary, dict(prototype="Frozen GraphGPS representation and readout with a bounded HydroTPC structural residual",
                       scope="Two frozen four-source experts; residual and checkpoint selection use source data only. "
                             "Step 0 is the exact GraphGPS safe fallback.",
                       seeds=protocol["seeds"], adapter_updates=protocol["updates"],
                       prediction_lock_sha256=sha(seal),
                       source_selection={str(seed): read(out / f"seed{seed}/SOURCE_SELECTION.json")
                                         for seed in protocol["seeds"]}, results=targets))
    print("GRAPHGPS_REPRESENTATION_RESIDUAL_COMPLETE", len(targets), summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="run", choices=("run", "status", "worker"))
    parser.add_argument("--project", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path)
    for option in ("checkpoint-run", "first-npz", "second-npz", "large-npz", "midscale-npz"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--targets", nargs="+", default=["midscale_external"],
                        choices=("first_external", "liao_external", "yangtze_24",
                                 "midscale_external"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 142], choices=SEEDS)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--device")
    parser.add_argument("--worker-seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    project = args.project.resolve()
    out = (args.out or project / "outputs/graphgps_representation_residual_pilot").resolve()
    if args.action == "worker":
        if args.worker_seed is None or args.device is None:
            parser.error("worker requires --worker-seed and --device")
        worker(out, args.worker_seed, args.device)
    elif args.action == "status":
        print("ADAPTERS", len(list(out.glob("seed*/SOURCE_SELECTION.json"))),
              "TARGET_PREDICTIONS", len(list(out.glob("seed*/*/PREDICTION_LOCK.json"))),
              "REPORT", (out / "GRAPHGPS_REPRESENTATION_RESIDUAL_REPORT.json").exists())
    else:
        require(args.updates > 0 and len(set(args.seeds)) == len(args.seeds)
                and len(set(args.targets)) == len(args.targets), "Invalid training budget, seeds or targets")
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            protocol = prepare(args, project, out)
            print("GRAPHGPS_REPRESENTATION_RESIDUAL_PREFLIGHT_PASS", protocol["seeds"], flush=True)
            run_jobs(out, args.seeds, args.devices)
            seal_predictions(out, protocol)


if __name__ == "__main__":
    main()
