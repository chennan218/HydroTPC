import hashlib,json,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(p)
def save(p,v):
 import torch
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');torch.save(v,t);t.replace(p)
def load(p,dev='cpu'):
 import torch
 try:return torch.load(p,map_location=dev,weights_only=False)
 except TypeError:return torch.load(p,map_location=dev)
def seed(s):
 import numpy as np,torch
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.set_num_threads(2)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
def rng():
 import numpy as np,torch
 return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
def restore(d):
 import numpy as np,torch
 random.setstate(d['python']);np.random.set_state(d['numpy']);torch.set_rng_state(d['torch'].cpu())
 if torch.cuda.is_available() and d['cuda'] is not None:torch.cuda.set_rng_state_all([x.cpu() for x in d['cuda']])
