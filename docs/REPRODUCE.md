# Reproduction levels

| Level | Inputs | What the command checks |
| --- | --- | --- |
| Public executable example | `requirements-demo.txt`, released source | Actual HydroTPC forward path, label-excluded target feature loading, prediction locking and independent toy scoring |
| Public aggregate consistency check | `results/*.csv`, S3 audit JSONs and `evidence/compute/` | Recheck S3/S4 CSV cells; recompute GraphGPS and HydroTPC missing-view means and sample SDs for manuscript Table 2 from S3 per-seed values; no raw rescore or new GPU timing |
| Frozen output verification | `model_artifacts/` | Check 20 checkpoint hashes, 100 prediction hashes and locks without target labels |
| Restricted numeric audit | Original NPZs, exact checkpoints, prediction locks, run protocol, original software environment | Target hashes, 10-seed predictions, grouped intervals and manuscript cells; available in the private evidence archive upon an authorized access arrangement |

From the repository root:

```bash
python -m examples.synthetic_quickstart --output outputs/synthetic_quickstart
python -m examples.verify_synthetic --output outputs/synthetic_quickstart
python scripts/check_public_tables.py
python scripts/verify_model_artifacts.py
python -m pytest -q tests/test_synthetic_example.py
```

Table S2 can only be inspected as an aggregate because its source target NPZs and per-candidate records are restricted. S3 and S4 can be checked against public aggregate JSONs, but their original bootstrap draws and benchmark runs are not independently recreated. Manuscript Table 2 is transcribed in `results/Table_2_Main_Results.csv`; only two missing-view rows have released per-seed values to support independent aggregate recomputation, as detailed in `results/TABLE2_PROVENANCE.md`. These CSV values are not computations performed by the quick start. Consult `results/PROVENANCE.md` for the restricted files and exact frozen hashes. A full paper rescore cannot honestly be claimed from this public subset alone.
