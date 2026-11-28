#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Reuse pg27. Never downgrade or replace its Torch/CUDA installation.
python - <<'PY'
import sys,torch
print('EXISTING_RUNTIME',sys.version.split()[0],torch.__version__,torch.version.cuda)
if sys.version_info[:2] < (3,9):raise SystemExit('Python >=3.9 required')
if torch.__version__.split('+')[0] not in ('2.4.0','2.4.1','2.5.0','2.5.1'):
 raise SystemExit('This bundle supports existing Torch 2.4.x/2.5.x; do not replace Torch automatically')
PY
wheel_url=$(python - <<'PY'
import torch
base='2.4.0' if torch.__version__.startswith('2.4') else '2.5.0'
cuda=('cu'+torch.version.cuda.replace('.','')) if torch.version.cuda else 'cpu'
print('https://data.pyg.org/whl/torch-'+base+'+'+cuda+'.html')
PY
)
python -m pip install --only-binary=:all: --no-deps --no-index --force-reinstall \
  torch-scatter==2.1.2 torch-sparse==0.6.18 -f "$wheel_url"
python -m pip install --no-deps torch-geometric==2.6.1 networkx==3.2.1 yacs==0.1.8
# PyG's pure Python requirements; torch is deliberately absent from this list.
python -m pip install aiohttp fsspec jinja2 psutil pyparsing requests tqdm numpy scipy scikit-learn PyYAML
python -m hydro_tpc.verify_sources
python - <<'PY'
from hydro_tpc.baselines.neural import glass_source,gps_source
from hydro_tpc.baselines.subgnn import sources as subgnn
from hydro_tpc.baselines.wlks import source as wlks
for fn in (glass_source,gps_source,subgnn,wlks):fn()
print('AUTHOR_COMPONENT_IMPORT_PASS; no training started')
PY
