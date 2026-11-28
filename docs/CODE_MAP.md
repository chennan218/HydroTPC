# Code map

The formal source files are preserved byte for byte against `config/SOURCE_CODE.json`. This SHA-256 registry attests frozen bytes and does not replace a readable guide to module roles or enable a full rerun without restricted inputs. This guide explains the entry points without changing that archival evidence.

| Goal | Entry point and role |
| --- | --- |
| Synthetic CPU demonstration | `examples.synthetic_quickstart` creates fictional snapshots and exercises `hydro_tpc.model.HydroRebuild`; `examples.verify_synthetic` checks the label-isolated prediction lock before toy scoring. |
| Formal training and source validation | `main.py` dispatches into `hydro_tpc.run`; `hydro_tpc.train` and `hydro_tpc.data` handle source-only training and monitoring masks. Real NPZs and upstream baselines are required. |
| Directed and scale-conditioned prediction | `hydro_tpc.model`, `hydro_tpc.structural_residual`, `hydro_tpc.scale_aware` and `hydro_tpc.predict` implement model inference and the candidate-count branch. |
| Label-free decision rules | `hydro_tpc.calibration` uses locked predictions and source-side controls; `hydro_tpc.score` reads target labels only after the prediction lock. |
| Public evidence checks | `examples.verify_release`, `scripts.check_public_tables` and `scripts.verify_model_artifacts` check package hashes, selected published aggregates and locked artifact bytes. These do not recreate unavailable source/target NPZs. |

Read `USER_GUIDE.md` and `REPRODUCE.md` before running formal commands. A full manuscript rerun is not possible from this public subset alone; `RESTRICTED_INPUTS.md` lists the missing files.
