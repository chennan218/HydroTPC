#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p outputs
exec 9>outputs/.ablation_pipeline
flock -n 9
python -u main.py start --stage ablation_smoke --foreground
python -u main.py start --stage ablation_formal --foreground
