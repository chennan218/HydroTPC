"""Run the four-source HydroTPC external evaluation."""
from __future__ import annotations

import argparse,concurrent.futures,datetime,fcntl,os,shutil,subprocess,sys,tarfile,threading
from pathlib import Path

from . import common
from .ablations import SCALE_VARIANT, SPLIT_VARIANTS, VARIANTS
from .archive import check_archive, check_dataset, import_data

ROOT=common.ROOT
SOURCES=('CN_PEARL_RIVER','CN_TAIHU_NETWORK','CN_YELLOW_RIVER','CN_YISHUSI_NETWORK')
DEFAULT_TARGET='CN_HYBAS_4060667920'
SEEDS=(42,142,242,342,442,542,642,742,842,942)
SMOKE_STAGES=('source_smoke','ablation_smoke','boundary_smoke','scale_smoke')
ABLATION_FORMAL_STAGES=('ablation_formal','boundary_formal','scale_formal')
MIDSCALE_STAGES=('midscale_pilot2','midscale_formal10')
STAGES=(*SMOKE_STAGES,'formal10',*ABLATION_FORMAL_STAGES,*MIDSCALE_STAGES)


def default_target_spec():
    lock=common.read(ROOT/'config/SOURCE_TARGET_LOCK.json')
    return dict(status='DEFAULT_FROZEN_TARGET',target=DEFAULT_TARGET,
        target_npz_sha256=lock['target_npz_sha256'],candidate_count_2015=135,
        size_range=[1,10**9],history_review_status='PASS',
        provenance_mode='legacy_frozen_gate')


def load_target_spec(path=None):
    if path is None:return default_target_spec()
    source=Path(path).resolve();spec=common.read(source)
    required=('target','target_npz_sha256','candidate_count_2015','size_range',
              'history_review_status','prelabel_freeze_sha256','build_report_sha256')
    missing=[key for key in required if key not in spec]
    if missing:raise ValueError('Midscale target manifest lacks: '+','.join(missing))
    if spec.get('status')!='MIDSCALE_SIZE_PASS':
        raise ValueError('Midscale target did not pass the preregistered size gate')
    if spec['history_review_status']!='PASS':
        raise ValueError('Independent-target history review must be PASS before evaluation')
    lo,hi=map(int,spec['size_range']);count=int(spec['candidate_count_2015'])
    if not lo<=count<=hi or [lo,hi]!=[300,3000]:
        raise ValueError('Midscale target must contain 300--3000 frozen 2015 candidates')
    target=str(spec['target'])
    if not target.startswith('CN_HYBAS_') or '/' in target or '..' in target:
        raise ValueError('Unsafe or non-frozen target identifier')
    spec=dict(spec);spec['manifest_path']=str(source);spec['manifest_sha256']=common.sha(source)
    return spec


def data_check(target_spec=None):
    import numpy as np
    target_spec=target_spec or default_target_spec();target=target_spec['target']
    expected=common.read(ROOT/'config/DATASET.json')['files']
    if target==DEFAULT_TARGET:
        lock=common.read(ROOT/'config/SOURCE_TARGET_LOCK.json')
        gate=common.read(ROOT/'config/EXTERNAL_GATE.json')
        if gate['status']!='STRUCTURAL_PASS_REVIEW_REQUIRED' or gate['issues'] or lock['status']!=gate['status']:
            raise ValueError('External structural gate did not pass')
        if set(gate['source_basins'])!=set(SOURCES) or gate['target']!=target or lock['target']!=target:
            raise ValueError('External target/source set changed')
        if lock['source_data_sha256']!=expected:raise ValueError('Source manifest differs from external gate')
        for field, filename in (('independence_manifest_sha256', 'HYDROTPC_EXTERNAL_INDEPENDENCE_4060667920.json'),
                                ('frozen_build_report_sha256', 'FROZEN_BUILD_REPORT.json')):
            if common.sha(ROOT/'config'/filename)!=lock[field]:
                raise ValueError('Frozen data provenance changed: '+filename)
    elif target_spec.get('status')!='MIDSCALE_SIZE_PASS' or target_spec.get('history_review_status')!='PASS':
        raise ValueError('Unapproved midscale target specification')
    result={}
    for basin in SOURCES+(target,):
        path=ROOT/'data'/(basin+'.npz');rel='data/'+basin+'.npz'
        if path.is_symlink() or not path.is_file():raise ValueError(f'Expected a regular dataset file: {path}')
        observed=common.sha(path)
        wanted=target_spec['target_npz_sha256'] if basin==target else expected[rel]
        if observed!=wanted:
            raise ValueError('Data hash differs: '+basin)
        with np.load(path,allow_pickle=False) as d:
            if d['candidate_year'].max()>2015 or d['node_year'].max()>2015:
                raise ValueError('Frozen protocol uses only 2012–2015: '+basin)
            if basin==target:
                count=int((d['candidate_year']==2015).sum())
                if count!=int(target_spec['candidate_count_2015']):
                    raise ValueError('Frozen target candidate count differs')
        result[rel]=observed
    return result


def preflight(target_spec=None):
    check_dataset()
    import torch,numpy,sklearn,platform
    from .models import NAMES
    from .data import load_source_graphs
    from .verify_sources import verify
    if set(common.read(ROOT/'config/experiment.json')['formal_models'])!=set(NAMES):raise ValueError('Frozen model registry changed')
    for rel,wanted in common.read(ROOT/'config/SOURCE_CODE.json')['files_sha256'].items():
        if common.sha(ROOT/rel)!=wanted:raise ValueError('Frozen model core changed: '+rel)
    verify()
    target_spec=target_spec or default_target_spec();target=target_spec['target']
    hashes=data_check(target_spec)
    graphs,audit=load_source_graphs(ROOT,'cpu',holdout=target)
    if len(graphs)!=4 or set(audit['source_basins'])!=set(SOURCES):raise ValueError('Four source graphs not loaded')
    if torch.cuda.device_count()<2:raise ValueError('Two visible GPUs required')
    if shutil.disk_usage(ROOT).free<2*1024**3:raise OSError('Need 2 GiB free')
    print('EXTERNAL_PREFLIGHT_PASS sources=',audit['source_basins'],'target=',target,flush=True)
    return hashes,dict(python=platform.python_version(),torch=torch.__version__,
        numpy=numpy.__version__,sklearn=sklearn.__version__,cuda=torch.version.cuda,
        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])


def worker(runroot,model,seed,gpu,phase,lane=None):
    script=runroot/'evidence/source/main.py'
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    log=('cpu.log' if gpu<0 else 'gpu%d_lane%d.log'%(gpu,lane))
    with (runroot/'logs'/log).open('a',buffering=1) as output:
        subprocess.run([sys.executable,'-u',str(script),'worker','--run',str(runroot),
            '--model',model,'--seed',str(seed),'--gpu',str(gpu),'--phase',phase],
            cwd=script.parent,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)


def queue(runroot,phase):
    cfg=common.read(runroot/'RUN.json')
    tasks=[(m,s) for m in cfg['models'] if m!='wlks' for s in cfg['seeds']]
    lanes=cfg['config']['gpu_workers_per_device']
    if lanes not in (1,2):raise ValueError('GPU lanes must be 1 or 2')
    stop=threading.Event()
    def gpu(i,lane):
        for j,(model,seed) in enumerate(tasks):
            if stop.is_set():break
            if j%(2*lanes)==2*lane+i:
                print(phase,model,seed,'GPU',i,'LANE',lane,flush=True)
                try:worker(runroot,model,seed,i,phase,lane)
                except Exception:stop.set();raise
    def cpu():
        if 'wlks' not in cfg['models']:return
        for seed in cfg['seeds']:
            if stop.is_set():break
            print(phase,'wlks',seed,'CPU',flush=True)
            try:worker(runroot,'wlks',seed,-1,phase)
            except Exception:stop.set();raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=2*lanes+1) as pool:
        jobs=[pool.submit(gpu,i,lane) for lane in range(lanes) for i in (0,1)]
        jobs.append(pool.submit(cpu))
        for job in jobs:job.result()


def pack(root):
    workspace=Path(common.read(root/'RUN.json')['workspace'])
    archive=(workspace/'outputs')/('HydroTPC_'+root.name+'_results.tar.gz')
    tmp=archive.with_name(archive.name+'.tmp')
    with tarfile.open(tmp,'w:gz') as out:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.is_symlink():continue
            if path.suffix in ('.py','.json','.txt','.md','.csv','.log','.npz','.sh','.yml','.yaml') or path.name=='first_basin.tar.gz' or path.name in ('LICENSE','LICENCE'):
                out.add(path,arcname=str(Path(root.name)/path.relative_to(root)))
    tmp.replace(archive)
    print('RESULT_PACKAGE',archive,flush=True)


def training_budget_audit(root):
    cfg=common.read(root/'RUN.json')
    if cfg['model_updates'] or 'fast_protocol' in cfg:
        raise ValueError('Per-model update override or early stopping is not allowed')
    expected=2 if cfg['stage'] in SMOKE_STAGES else 200
    records={}
    for model in cfg['models']:
        for seed in cfg['seeds']:
            folder=root/model/('seed%d'%seed)
            complete=common.read(folder/'COMPLETE.json')
            history=common.read(folder/'HISTORY.json')['history']
            if model=='wlks':
                grid=len(cfg['config']['wlks_k'])*len(cfg['config']['wlks_depths'])*len(cfg['config']['wlks_C'])
                if len(history)!=grid or not 1<=complete['selected_step']<=grid:
                    raise ValueError('WLKS source-only grid incomplete: '+str(seed))
                records[model+'/'+str(seed)]=dict(kind='kernel_svm_search',configurations=grid,
                    svm_max_iter=20000,selected_configuration=complete['selected_step'])
            else:
                if complete['trained_steps']!=expected or [row['step'] for row in history]!=list(range(1,expected+1)):
                    raise ValueError('Neural optimizer updates differ: '+model+'/'+str(seed))
                if complete['identity']['updates']!=expected:
                    raise ValueError('Saved optimizer budget differs: '+model+'/'+str(seed))
                records[model+'/'+str(seed)]=dict(kind='neural_optimizer',completed_updates=expected,
                    selected_checkpoint_step=complete['selected_step'])
    common.write(root/'TRAINING_BUDGET_AUDIT.json',dict(status='PASS',
        neural_budget=expected,selection_interval=cfg['config']['selection_interval'],
        fast_protocol=False,models=records))
    print('TRAINING_BUDGET_PASS',len(records),'tasks',flush=True)


def master(root):
    cfg=common.read(root/'RUN.json')
    workspace=Path(cfg['workspace'])
    with (workspace/'outputs/.external_queue').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (root/'ERROR.json').unlink(missing_ok=True)
        queue(root,'train')
        training_budget_audit(root)
        if cfg['stage'] in SMOKE_STAGES:
            pack(root)
            common.write(root/'SOURCE_SMOKE_COMPLETE.json',dict(target_predictions_run=False,
                models=cfg['models'],seeds=cfg['seeds'],source_only=True))
            print('SOURCE_SMOKE_COMPLETE_STOPPED',cfg['stage'],flush=True);return
        record={m+'/'+str(s):common.sha(root/m/('seed%d'%s)/'selected.pt') for m in cfg['models'] for s in cfg['seeds']}
        if (root/'SELECTION_RECORD.json').exists() and common.read(root/'SELECTION_RECORD.json')!=record:
            raise ValueError('Selection record changed on resume')
        common.write(root/'SELECTION_RECORD.json',record)
        print('SOURCE_SELECTION_LOCKED',len(record),flush=True)
        queue(root,'predict')
        from .score import score
        score(root)
        pack(root);print('COMPLETE_STOPPED',cfg['stage'],flush=True)


def launch(root, foreground=False):
    log=root/'logs/master.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as output:
        process=subprocess.Popen([sys.executable,'-u',str(root/'evidence/source/main.py'),
            'master','--run',str(root)],stdin=subprocess.DEVNULL,stdout=output,
            stderr=subprocess.STDOUT,start_new_session=True)
    (ROOT/'outputs/LATEST_EXTERNAL.txt').write_text(str(root)+'\n')
    print('STARTED',root,'PID',process.pid)
    print('tail -n 40 -F '+str(log),flush=True)
    if foreground and process.wait()!=0:
        raise RuntimeError(f'Experiment failed. See {log}')


def start(stage,gpu_workers_per_device=1,foreground=False,target_manifest=None):
    target_spec=load_target_spec(target_manifest)
    target=target_spec['target']
    if stage in MIDSCALE_STAGES and target_manifest is None:
        raise ValueError('Midscale stages require --target-manifest')
    if stage not in MIDSCALE_STAGES and target_manifest is not None:
        raise ValueError('--target-manifest is reserved for preregistered midscale stages')
    hashes,environment=preflight(target_spec)
    p=common.read(ROOT/'config/experiment.json')
    p['gpu_workers_per_device']=gpu_workers_per_device
    if tuple(p['seeds'])!=SEEDS or p['updates']!=200 or p['selection_interval']!=10:
        raise ValueError('Ten seeds, 200 updates and checkpoint rule changed')
    if stage=='ablation_smoke':
        if gpu_workers_per_device!=1:
            raise ValueError('Use one worker per GPU for the two-GPU check')
        models=['hydrotpc',*VARIANTS]
    elif stage=='ablation_formal':
        models=list(VARIANTS)
    elif stage in ('boundary_smoke','boundary_formal'):
        models=list(SPLIT_VARIANTS)
    elif stage in ('scale_smoke','scale_formal'):
        models=[SCALE_VARIANT]
    elif stage=='source_smoke':
        models=['hydrotpc']
    elif stage in MIDSCALE_STAGES:
        models=['graphgps','wlks','hydrotpc']
    else:
        models=list(p['formal_models'])
    seeds=[42,142] if stage in ('ablation_smoke','boundary_smoke','scale_smoke','midscale_pilot2') else [42] if stage=='source_smoke' else list(SEEDS)
    updates=2 if stage in SMOKE_STAGES else 200
    # Primary external comparison uses a common 200-update neural budget.
    # The historical 600-update GraphGPS branch was never established as a
    # necessary convergence budget; any longer run is a separate sensitivity.
    model_updates={}
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    root=ROOT/'outputs'/('external_'+stage+'_'+stamp)
    (root/'evidence/source/data').mkdir(parents=True)
    for path in ROOT.rglob('*'):
        rel=path.relative_to(ROOT)
        if not path.is_file() or any(x in ('outputs','data','results','docs','scripts','__pycache__','.git') for x in rel.parts):continue
        if path.suffix not in ('.py','.json','.md','.sh','.txt','.yml','.yaml') and path.name not in ('LICENSE','LICENCE'):continue
        dest=root/'evidence/source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    if stage in ABLATION_FORMAL_STAGES:
        snapshot_results=root/'evidence/source/results'
        snapshot_results.mkdir()
        shutil.copyfile(ROOT/'results/first_basin.tar.gz', snapshot_results/'first_basin.tar.gz')
    for basin in SOURCES+(target,):
        filename=basin+'.npz'
        shutil.copyfile(ROOT/'data'/filename, root/'evidence/source/data'/filename)
    cfg=dict(stage=stage,protocol='four_source_external',source_basins=list(SOURCES),
        holdout=target,target_spec=target_spec,models=models,seeds=seeds,updates=updates,model_updates=model_updates,
        config=p,workspace=str(ROOT),data_project=str(root/'evidence/source'),
        data_sha256=hashes,pretrained=False,environment=environment,
        target_usage=('source-only 2012–14 training; source-only 2015 checkpoint and threshold selection; '
                      'target feature inference and label-free coverage calibration lock before any '
                      'target labels/weights open'))
    common.write(root/'RUN.json',cfg)
    launch(root,foreground=foreground)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('check-data','import-data','audit-results','preflight','start','master','worker','status','resume','pack'))
    ap.add_argument('--stage',choices=STAGES,default='source_smoke')
    ap.add_argument('--run',type=Path);ap.add_argument('--model');ap.add_argument('--seed',type=int)
    ap.add_argument('--gpu-workers-per-device',type=int,choices=(1,2),default=1)
    ap.add_argument('--gpu',type=int,default=0);ap.add_argument('--phase',choices=('train','predict'),default='train')
    ap.add_argument('--file', type=Path, help='Frozen NPZ to import')
    ap.add_argument('--foreground', action='store_true', help='Wait for the experiment and return its exit status')
    ap.add_argument('--rescore', action='store_true', help='Recompute the historical scores with the frozen target')
    ap.add_argument('--target-manifest', type=Path,
                    help='Preregistered MIDSCALE_TARGET_MANIFEST.json; only for midscale stages')
    a=ap.parse_args()
    if a.action=='import-data' and a.file is None:ap.error('import-data requires --file')
    if a.action in ('worker','master') and a.run is None:ap.error(a.action+' requires --run')
    try:
        if a.action=='check-data':check_dataset()
        elif a.action=='import-data':import_data(a.file)
        elif a.action=='audit-results':check_archive(rescore=a.rescore)
        elif a.action=='preflight':preflight(load_target_spec(a.target_manifest))
        elif a.action=='start':start(a.stage,a.gpu_workers_per_device,foreground=a.foreground,
                                     target_manifest=a.target_manifest)
        elif a.action=='master':master(a.run)
        elif a.action=='worker':
            import torch
            cfg=common.read(a.run/'RUN.json')
            if data_check(cfg.get('target_spec'))!=cfg['data_sha256']:raise ValueError('Source or target data changed')
            if a.model not in cfg['models'] or a.seed not in cfg['seeds']:raise ValueError('Unregistered task')
            if a.gpu>=0:torch.cuda.set_device(a.gpu)
            device=torch.device('cpu' if a.gpu<0 else 'cuda:%d'%a.gpu)
            if a.phase=='train':from .train import run
            else:
                if cfg['stage'] in SMOKE_STAGES:raise ValueError('Smoke does not predict target')
                from .predict import run
            run(a.run,a.model,a.seed,device)
        else:
            latest=ROOT/'outputs/LATEST_EXTERNAL.txt'
            if a.run is None and not latest.is_file():
                raise ValueError('No local run. Start an experiment or pass --run.')
            root=(a.run or Path(latest.read_text().strip())).resolve()
            if a.action=='resume':
                if (root/'COMPLETE.json').exists() or (root/'SOURCE_SMOKE_COMPLETE.json').exists():raise ValueError('Already finished')
                launch(root,foreground=a.foreground)
            elif a.action=='pack':pack(root)
            else:
                cfg=common.read(root/'RUN.json')
                print('RUN',root,'STAGE',cfg['stage'])
                for status in sorted(root.glob('*/seed*/STATUS.json')):
                    state=common.read(status)
                    print(str(status.relative_to(root)),state.get('step',state.get('phase')))
                print('PREDICTED',len(list(root.glob('*/seed*/PREDICTED.json'))),'/',len(cfg['models'])*len(cfg['seeds']))
                if (root/'COVERAGE_CALIBRATION_LOCK.json').exists():
                    calibration=common.read(root/'COVERAGE_CALIBRATION_LOCK.json')
                    print('COVERAGE_CALIBRATION',calibration['status'],len(calibration['cases']),'cases')
                print('COMPLETE_STOPPED' if (root/'COMPLETE.json').exists() else
                      'SOURCE_SMOKE_COMPLETE_STOPPED' if (root/'SOURCE_SMOKE_COMPLETE.json').exists() else 'See logs/master.log')
        return 0
    except Exception as error:
        if a.action in ('check-data','import-data','audit-results','preflight'):
            print(error,file=sys.stderr,flush=True)
        else:
            import traceback;traceback.print_exc()
        if a.action=='master' and a.run is not None:
            common.write(a.run/'ERROR.json',dict(error=repr(error)))
            try:pack(a.run)
            except Exception:pass
        return 2



