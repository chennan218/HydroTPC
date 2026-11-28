# User guide

## Quick start

Run commands from the repository root. Install Python, NumPy and PyTorch as described in `INSTALL.md`.

```bash
python -m examples.synthetic_quickstart --output outputs/synthetic_quickstart
python -m examples.verify_synthetic --output outputs/synthetic_quickstart
python scripts/check_public_tables.py
```

`--output` chooses a new or existing writable directory. The example currently fixes the synthetic source years to 2012–2014, the target year to 2015, training to 30 small CPU steps and the decision threshold to 0.5. The example has no GPU option and should complete on CPU. Repeating in a directory overwrites the generated toy files; use separate directories to retain past toy runs.

## Inputs and outputs

The generator produces two fictional, five-node river snapshots per year. Each NPZ contains arrays for four indicators at two observation positions (`values` shape `[nodes, 2, 4]`), observation masks, 11 context features, directed edges, candidate node memberships, dates, labels and weights. Only source labels enter training. The target feature loader excludes target `labels` and `weights`. The run writes `SOURCE_2012.npz`, `SOURCE_2013.npz`, `SOURCE_2014.npz`, `TARGET_2015.npz`, `MODEL_STATE.pt`, `PREDICTIONS.npz`, `PREDICTION_LOCK.json` and `REPORT.json` under `--output`.

The verifier checks every input, checkpoint and prediction SHA-256 before it reads target labels. It rejects changed or missing files and a candidate-order mismatch. Its Macro-F1 and AP describe only the four synthetic target candidates; they have no relationship to the numerical manuscript claims. `check_public_tables.py` checks published supplementary S3/S4 rows against aggregate JSON and verifies S4 means and sample standard deviations from the 50 included seed profiles. It also verifies the two independently supported missing-view rows of the transcribed manuscript Table 2 using ten per-seed S3 records. It does not independently rerun the other main-table cells, bootstrap or GPU profiling.

## Formal experiment

The frozen formal experiment uses `main.py` and `config/experiment.json` with 10 seeds and 200 updates for source models. It requires the original NPZ inputs, `config/FROZEN_BUILD_REPORT.json`, the historical full run container `results/first_basin.tar.gz` where applicable, the original baseline upstream snapshots and the corresponding target manifests. This repository retains a byte-checked subset of expert checkpoints and predictions in `model_artifacts/`; they do not replace the complete run directory or its target labels. Do not pass toy files to `main.py`: the formal hash and structural checks will reject them. `docs/RESTRICTED_INPUTS.md` lists expected paths and the audit boundary.
