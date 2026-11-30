# HydroTPC

Source code and an executable example for **HydroTPC: Cross-Basin Water-Quality Anomaly Subgraph Identification under Missing Monitoring Stations**. This repository accompanies the submission to *Computers & Geosciences*. The source snapshot was curated from the authors' frozen 27 November 2026 release.

## What can be reproduced here

The CPU example runs the actual `HydroRebuild` model on generated, synthetic river snapshots. It trains on synthetic 2012–2014 sources, constructs target features without reading target labels, seals the 2015 prediction and input hashes, and only then reads target labels for independent scoring. The toy metrics are **not paper results**.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m examples.synthetic_quickstart --output outputs/synthetic_quickstart
python -m examples.verify_synthetic --output outputs/synthetic_quickstart
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. See [installation](docs/INSTALL.md) and [the example guide](docs/SYNTHETIC_EXAMPLE.md).

The example writes `SOURCE_*.npz`, `TARGET_2015.npz`, `MODEL_STATE.pt`, `PREDICTIONS.npz`, `PREDICTION_LOCK.json`, and `REPORT.json` in the chosen output directory. The generated files are ignored by Git.

## Manuscript evidence and its limits

[`results/`](results/) contains a manuscript Table 2 transcription, supplementary tables S2–S4 and an independent audit summary for the frozen 688-candidate replay. [`model_artifacts/`](model_artifacts/) contains 20 matched expert checkpoints, 100 locked prediction files and their SHA-256 lineage. The manuscript's numerical results still require the exact source/target NPZs and source-specific protocol for independent scoring. The 688 predictions in `model_artifacts/replay_688/` were regenerated on the same frozen target and expert checkpoint hashes in an audited replay; the historical prediction bytes were not recovered. See [Table 2 provenance](results/TABLE2_PROVENANCE.md), [results provenance](results/PROVENANCE.md), [data access](docs/DATA_AVAILABILITY.md), and [reproduction levels](docs/REPRODUCE.md).

No raw monitoring measurements, target label arrays or third-party vendored snapshots are part of this repository. Frozen target configuration and build scripts **do contain integer station and river-reach identifiers** from the documented research workflow. Source-product attributions and limits are in [data availability](docs/DATA_AVAILABILITY.md). A successful synthetic run is not independent verification of any reported manuscript score.

The archived WLKS predictions for the first external target are byte-identical across all ten seed-labelled files, including their candidate IDs, logits and thresholds. This is consistent with the reported between-seed ±0.000 for that deterministic baseline; it does not independently reproduce its F1/AP scores without target labels.

## Repository map

| Path | Purpose |
| --- | --- |
| `hydro_tpc/` | Original HydroTPC source and experimental adapters from the frozen source snapshot |
| `scripts/` | Original analyses and audit scripts, including the synthetic fixture generator |
| `examples/` | Independently runnable CPU quick start and hash-checked scoring |
| `config/` | Frozen protocol settings and upstream revision records; hashes identify restricted inputs |
| `results/` | Public aggregate tables and explicit result provenance |
| `results/Table_4_Other_Targets.csv` | Nine manuscript Table 4 rows, with limited public aggregate cross-checks |
| `docs/CODE_MAP.md` | Entry points and module navigation without editing the frozen source |
| `tests/` | Original unit tests plus synthetic isolation and tamper tests |
| `evidence/compute/` | Per-seed computational profiles and their aggregate JSON for Table S4 |
| `supplement/scripts/` | Source-only tau sensitivity, WLKS external audit and GraphGPS comparison scripts from the supplement add-on |
| `model_artifacts/` | 20 matched author checkpoints, 100 locked predictions, locks and byte-level provenance |

The formal `main.py preflight` requires original dataset hashes, model dependencies and two GPUs; it is **not** the synthetic entry point. Some official baseline adapters require their separately obtained upstream source. See the [user guide](docs/USER_GUIDE.md), [missing input inventory](docs/RESTRICTED_INPUTS.md) and [third-party dependencies](THIRD_PARTY_NOTICES.md). You can check S3/S4 aggregates and the independently supported subset of Table 2 against released JSON with `python scripts/check_public_tables.py`. The remaining Table 2 cells are transcriptions of the manuscript, not independent reruns.
A parallel provenance note for the three other-target settings is in [Table 4 provenance](results/TABLE4_PROVENANCE.md).

Check model artifact checksums and all 100 prediction locks with `python scripts/verify_model_artifacts.py`. This command does not open target labels or claim that the full manuscript scores are independently reproduced.

## Citation and rights

The authors' original code is licensed under [MIT](LICENSE). Third-party source and underlying input datasets are neither bundled nor relicensed. Cite the peer-reviewed article after publication; before then, identify this repository by its public release tag and commit. No DOI is claimed until one exists.

## Frozen build report provenance (30 November 2026 addendum)

The original-byte first-target `config/FROZEN_BUILD_REPORT.json` now accompanies the current `main` branch. Its SHA-256 matches the already published source-target lock. [The provenance note](docs/FROZEN_BUILD_PROVENANCE.md) explains its guarded counts and unresolved historical-use review. It is not a substitute for the restricted input NPZs and is included in the v1.0.1 source snapshot; the v1.0.0 tag remains unchanged.
