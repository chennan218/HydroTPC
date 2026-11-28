"""Verify the frozen dataset and historical prediction records on CPU."""
import hashlib
import io
import json
import math
import tarfile
import zipfile
from pathlib import Path
import tempfile

from . import common


def _equivalent(left, right):
    """Compare archived reports while tolerating machine-roundoff only."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys()==right.keys() and all(_equivalent(left[key],right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left)==len(right) and all(_equivalent(a,b) for a,b in zip(left,right))
    if isinstance(left, (int,float)) and isinstance(right, (int,float)):
        return math.isclose(float(left),float(right),rel_tol=0.,abs_tol=1e-12)
    return left==right


def data_manifest():
    config = common.ROOT / 'config'
    sources = common.read(config / 'DATASET.json')['files']
    lock = common.read(config / 'SOURCE_TARGET_LOCK.json')
    if sources != lock['source_data_sha256']:
        raise ValueError('Source dataset manifests disagree')
    return {**sources, f"data/{lock['target']}.npz": lock['target_npz_sha256']}


def import_data(source):
    source = source.resolve()
    relative = f'data/{source.name}'
    expected = data_manifest().get(relative)
    if expected is None:
        raise ValueError(f'Unregistered dataset filename: {source.name}')
    if common.sha(source) != expected:
        raise ValueError(f'SHA-256 mismatch: {source}')
    destination = common.ROOT / relative
    if destination.is_symlink():
        raise ValueError(f'Remove the existing data symlink first: {destination}')
    if destination.exists():
        if not destination.is_file() or common.sha(destination) != expected:
            raise ValueError(f'Existing file differs; move it before importing: {destination}')
        print('DATA_PRESENT', relative, expected)
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with source.open('rb') as original:
                for chunk in iter(lambda: original.read(1024 * 1024), b''):
                    handle.write(chunk)
            handle.close()
            if common.sha(temporary) != expected:
                raise ValueError(f'Dataset changed while copying: {source}')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    print('DATA_IMPORTED', relative, expected)


def check_dataset():
    issues = []
    for relative, expected in data_manifest().items():
        path = common.ROOT / relative
        if path.is_symlink():
            issues.append(f'{relative}: external symlink')
        elif not path.is_file():
            print('DATA_MISSING', relative, expected)
            issues.append(f'{relative}: missing')
        elif common.sha(path) != expected:
            issues.append(f'{relative}: SHA-256 mismatch')
        else:
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    issues.append(f'{relative}: invalid NPZ member')
                    continue
            print('DATA_OK', relative, expected)
    if issues:
        raise ValueError('\n'.join(issues))


def check_archive(rescore=False):
    with tarfile.open(common.ROOT / 'results/first_basin.tar.gz', 'r:gz') as archive:
        members = {}
        for member in archive:
            parts = Path(member.name).parts
            if member.isfile() and len(parts) >= 2:
                members['/'.join(parts[1:])] = member

        def read_bytes(relative):
            with archive.extractfile(members[relative]) as stream:
                return stream.read()

        def read_json(relative):
            return json.loads(read_bytes(relative))

        config = read_json('RUN.json')
        lock = read_json('PREDICTION_LOCK.json')
        report = read_json('REPORT.json')
        calibration = (read_json('COVERAGE_CALIBRATION_LOCK.json')
                       if 'COVERAGE_CALIBRATION_LOCK.json' in members else None)
        selection = read_json('SELECTION_RECORD.json')
        budget = read_json('TRAINING_BUDGET_AUDIT.json')
        expected_tasks = {f'{model}/{seed}' for model in config['models'] for seed in config['seeds']}
        if len(expected_tasks) != 80 or any(set(record) != expected_tasks for record in
                (lock['prediction_sha256'], selection, budget['models'])):
            raise ValueError('Historical task coverage differs from the 80-task protocol')
        target = common.read(common.ROOT / 'config/SOURCE_TARGET_LOCK.json')['target']
        if config['data_sha256'] != data_manifest() or lock['target'] != target or config['holdout'] != target:
            raise ValueError('Historical dataset identity differs')
        if lock['target_sha256'] != data_manifest()[f'data/{target}.npz'] or lock['checkpoint_sha256'] != selection:
            raise ValueError('Historical selection or target lock differs')
        if lock['target_labels_read'] or lock['target_weights_read'] or not lock['all_predictions_frozen_before_target_scoring']:
            raise ValueError('Historical lock is missing the label-blind declaration')
        if hashlib.sha256(read_bytes('PREDICTION_LOCK.json')).hexdigest() != report['prediction_lock_sha256']:
            raise ValueError('Historical report refers to a different prediction lock')
        calibration_hash=report.get('coverage_calibration_lock_sha256')
        if calibration_hash is not None:
            if calibration is None:
                raise ValueError('Historical report refers to a missing coverage calibration lock')
            if hashlib.sha256(read_bytes('COVERAGE_CALIBRATION_LOCK.json')).hexdigest()!=calibration_hash:
                raise ValueError('Historical report refers to a different coverage calibration lock')
            if (calibration['target_labels_read'] or calibration['target_weights_read'] or
                    not calibration['all_predictions_frozen_before_calibration'] or
                    not calibration['calibration_frozen_before_target_scoring']):
                raise ValueError('Coverage calibration lock is missing label-blind declarations')
        if budget['status'] != 'PASS' or budget['neural_budget'] != 200:
            raise ValueError('Historical training budget differs')

        def prediction(model, seed):
            return io.BytesIO(read_bytes(f'{model}/seed{seed}/TARGET_PREDICTIONS.npz'))

        for key, wanted in lock['prediction_sha256'].items():
            model, seed = key.split('/')
            if hashlib.sha256(prediction(model, seed).getbuffer()).hexdigest() != wanted:
                raise ValueError(f'Historical prediction hash differs: {key}')
            item = read_json(f'{model}/seed{seed}/PREDICTED.json')
            if (item['prediction_sha256'] != wanted or item['checkpoint_sha256'] != selection[key]
                    or item['target_sha256'] != lock['target_sha256']
                    or item['target_labels_read'] or item['target_weights_read']):
                raise ValueError(f'Historical prediction declaration differs: {key}')
        print('HISTORICAL_PREDICTIONS_OK', len(expected_tasks))
        if rescore:
            from .score import evaluate

            target_path = common.ROOT / 'data' / f'{target}.npz'
            if not target_path.is_file() or common.sha(target_path) != lock['target_sha256']:
                raise ValueError(f'Frozen target NPZ is required for scoring: {target_path}')
            controls, summary, rows = evaluate(config, target_path, prediction,
                                                calibration_lock=calibration)
            if (not _equivalent(controls,report['controls']) or
                    not _equivalent(summary,report['summary']) or
                    not _equivalent(rows,report['rows'])):
                raise ValueError('Historical scores differ from the archived report')
            print('HISTORICAL_SCORES_OK', len(rows), 'scenario scores')
        for model, metrics in report['summary'].items():
            name = 'HydroTPC' if model == config['config']['paper_model_internal_id'] else model
            f1 = metrics['macro_f1']['station_mean_percent']
            ap = metrics['ap_raw_logit']['station_mean_percent']
            print(f'{name:10s} Macro-F1 {f1:7.3f}%  AP {ap:7.3f}%')
        result=dict(config, report=report)
        if calibration is not None:result['coverage_calibration']=calibration
        return result, hashlib.sha256(read_bytes('REPORT.json')).hexdigest()
