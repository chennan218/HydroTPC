import copy,statistics,time,shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from . import common
from .ablations import DISABLED_COMPONENTS
from .models import build
from .data import load_source_graphs,training_view,validation_view
from .losses import weighted_bce,soft_macro_f1,pairwise,reconstruct
from .rng_guard import isolated_evaluation_rng
from .domain import _domain_weights
from .metrics import tensor_development_metrics
from .hard_training import prepare_hard_views,hard_bce,boundary_stability,HARD_SHARE,HARD_BOUNDARY_WEIGHT,HARD_WARMUP
from .structure_model import NORMALIZED_TASK_SHARE,SCALE_CONSISTENCY_WEIGHT,SCALE_WARMUP

def validation(model,graphs,p):
 bank=[]
 for mode,r,s in [('clean',0,0)]+[(m,r,s) for m in p['selection_modes'] for r in p['selection_removals'] for s in p['selection_mask_seeds']]:
  for g in graphs:
   view=validation_view(g,'station' if mode=='clean' else mode,r,s)
   bank.append((dict(basin=g['basin'],mode=mode,removal=r,mask_seed=s),view,model.prepare(view)))
 return bank

@torch.no_grad()
def profile(model,bank,p):
 model.eval();rows=[]
 with isolated_evaluation_rng(91701):
  for meta,g,x in bank:
   d=tensor_development_metrics(g,model(x)['logits'],p['budget_fraction'])
   rows.append(dict(meta,**{k:d[k] for k in ('macro_f1','ap','threshold_logit')}))
 missing=[r for r in rows if r['mode']!='clean'];clean=[r for r in rows if r['mode']=='clean']
 mean=lambda a,k:statistics.mean(r[k] for r in a)
 f1=mean(missing,'macro_f1');ap=mean(missing,'ap')
 return dict(rows=rows,macro_f1=f1,ap=ap,clean_f1=mean(clean,'macro_f1'),clean_ap=mean(clean,'ap'),
             score=[f1,ap,min(mean([r for r in missing if r['basin']==b],'macro_f1') for b in {r['basin'] for r in missing}),mean(clean,'macro_f1')])

def task_loss(z,g,p):return p['classification_weight']*weighted_bce(z,g)+p['macro_f1_weight']*soft_macro_f1(z,g)+p['rank_weight']*pairwise(z,g,p['rank_candidates'])

def risk(model,name,g,clean,views,p,step,cycle,hard=None):
 if name=='hydrotpc' or name in DISABLED_COMPONENTS:
  inputs=(clean,views[0]);alternate=((step-1)//cycle)%2
  disabled=DISABLED_COMPONENTS.get(name)
  if disabled=='structure_normalization':
   outputs=[model(x) for x in inputs];norm=None
  else:
   outputs,norm=model.training_views(inputs,alternate)
  zs=[o['logits'] for o in outputs]
  raw=torch.stack([task_loss(z,g,p) for z in zs]).mean()
  value=raw
  if norm is not None:
   value=(1-NORMALIZED_TASK_SHARE)*raw+NORMALIZED_TASK_SHARE*task_loss(norm['logits'],g,p)
   if disabled!='scale_consistency':
    teacher=zs[alternate].detach()
    value+=SCALE_CONSISTENCY_WEIGHT*min(1.,step/SCALE_WARMUP)*F.smooth_l1_loss(norm['logits'],teacher)
  consistency=p['consistency_weight']*F.smooth_l1_loss(zs[1],zs[0].detach())
  if disabled!='imputation':
   value+=p['reconstruction_weight']*reconstruct(inputs[0],inputs[1],outputs[1])+consistency
  else:
   value+=consistency
  if hard is not None:
   h=model(hard);hz=h['logits']
   hv=p['classification_weight']*hard_bce(hz,g)+p['macro_f1_weight']*soft_macro_f1(hz,g)+p['rank_weight']*pairwise(hz,g,p['rank_candidates'])
   boundary_loss=HARD_BOUNDARY_WEIGHT*boundary_stability(hz,zs[0],g)
   if disabled!='imputation':
    hv+=p['reconstruction_weight']*reconstruct(clean,hard,h)+boundary_loss
   else:
    hv+=boundary_loss
   value+=HARD_SHARE*min(1.,step/HARD_WARMUP)*hv
  return value
 inputs=(clean,*views);outs=[model(x) for x in inputs];zs=[o['logits'] for o in outs]
 value=torch.stack([task_loss(z,g,p) for z in zs]).mean()
 return value

def run(runroot,name,seed,dev):
 if name=='wlks':
  from .baselines.wlks import run as fit_wlks
  return fit_wlks(runroot,name,seed,dev)
 record=dict(common.read(runroot/'RUN.json'))
 record['updates']=record.get('model_updates',{}).get(name,record['updates'])
 p=record['config'];out=runroot/name/('seed%d'%seed);out.mkdir(parents=True,exist_ok=True)
 ident=dict(name=name,seed=seed,updates=record['updates'],data_sha256=record['data_sha256'],holdout=record['holdout'])
 if (out/'COMPLETE.json').exists():
  d=common.read(out/'COMPLETE.json')
  if d['identity']!=ident or common.sha(out/'selected.pt')!=d['checkpoint_sha256']:raise ValueError('Saved task differs')
  print('SKIP_COMPLETE',name,seed,flush=True);return
 if record.get('protocol')!='four_source_external':raise ValueError('Use main.py with the frozen external protocol')
 common.seed(seed)
 graphs,audit=load_source_graphs(Path(record['data_project']),dev,holdout=record['holdout'])
 if len(graphs)!=4 or set(audit['source_basins'])!=set(record['source_basins']) or record['holdout'] in audit['source_basins']:
  raise ValueError('External training must contain exactly four non-target basins')
 audit['holdout_not_opened']=record['holdout'];audit['source_selector']='four frozen HydroTPC source graphs'
 model=build(name,p).to(dev);train=[training_view(g,'station',0,p['training_mask_seeds'][0]) for g in graphs]
 hydro=name=='hydrotpc' or name in DISABLED_COMPONENTS
 disabled=DISABLED_COMPONENTS.get(name)
 normalization=model.fit_source_structure(train) if hydro and disabled!='structure_normalization' else None
 clean=[model.prepare(g) for g in train];bank=[]
 modes=('station',) if hydro else ('station','station_indicator')
 for ms in p['training_mask_seeds']:
  for r in p['training_removals']:
   bank.append([[model.prepare(training_view(g,m,r,ms),clean[i]) for i,g in enumerate(graphs)] for m in modes])
 hard,_=prepare_hard_views(model,train,clean) if hydro and disabled!='hard_station_training' else (None,None)
 val=validation(model,graphs,p);params=list(model.parameters());opt=torch.optim.AdamW(params,lr=p['learning_rate'],weight_decay=p['weight_decay'])
 done=0;history=[];best=None;q=np.zeros(len(graphs));ema=q.copy();started=time.time()
 if (out/'last.pt').exists():
  saved=common.load(out/'last.pt',dev)
  if saved['identity']!=ident:raise ValueError('Resume task mismatch; create a new run')
  model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);done=saved['step'];history=saved['history'];best=saved['best'];q=saved['q'];ema=saved['ema'];common.restore(saved['rng'])
 for step in range(done+1,record['updates']+1):
  tick=time.perf_counter()
  if shutil.disk_usage(out).free<512*1024**2:raise OSError('Need0.5GiB free')
  model.train();opt.zero_grad(set_to_none=True);v=bank[(step-1)%len(bank)];risks=[]
  for i,g in enumerate(train):
   hv=hard[(step//2-1)%len(hard)][i] if hard is not None and step%2==0 else None
   risks.append(risk(model,name,g,clean[i],[view[i] for view in v],p,step,len(bank),hv))
  stack=torch.stack(risks);_,w=_domain_weights(q,p['domain_uniform_mix'],p['maximum_domain_weight'])
  loss=(stack*torch.as_tensor(w,device=dev,dtype=stack.dtype)).sum()+p['cvar_weight']*stack.topk(2).values.mean()
  if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite loss')
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,p['gradient_clip'])
  if not bool(torch.isfinite(norm)):raise FloatingPointError('Nonfinite gradient')
  opt.step();ema=.8*ema+.2*stack.detach().cpu().numpy();q=np.clip(q+p['group_dro_eta']*(ema-ema.mean()),-5,5)
  row=dict(step=step,loss=float(loss.detach()))
  row['timing']=dict(train_seconds=time.perf_counter()-tick,validation_seconds=0.)
  if step%p['selection_interval']==0 or step==record['updates']:
   tick=time.perf_counter()
   pr=profile(model,val,p);row['profile']=pr
   if best is None or tuple(pr['score'])>tuple(best['profile']['score']):
    best=dict(step=step,profile=pr,model=copy.deepcopy(model.state_dict()))
   print('TRAIN',name,seed,step,'F1',pr['macro_f1'],'AP',pr['ap'],flush=True)
   row['timing']['validation_seconds']=time.perf_counter()-tick
  history.append(row)
  tick=time.perf_counter()
  common.save(out/'last.pt',dict(identity=ident,model=model.state_dict(),optimizer=opt.state_dict(),step=step,history=history,best=best,q=q,ema=ema,rng=common.rng()))
  row['timing']['checkpoint_seconds']=time.perf_counter()-tick
  common.write(out/'STATUS.json',row)
  if step%p['selection_interval']==0 or step==record['updates']:
   print('TIMING',name,seed,step,row['timing'],flush=True)
 model.load_state_dict(best['model']);common.save(out/'selected.pt',dict(identity=ident,model=model.state_dict(),profile=best['profile'],selected_step=best['step'],audit=audit))
 common.write(out/'HISTORY.json',dict(history=history))
 common.write(out/'COMPLETE.json',dict(identity=ident,selected_step=best['step'],trained_steps=len(history),checkpoint_sha256=common.sha(out/'selected.pt'),profile=best['profile'],source_audit=audit,normalization=normalization,seconds=time.time()-started))
