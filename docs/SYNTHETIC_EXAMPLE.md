# Synthetic example and expected files

Run from the repository root:

```bash
python -m examples.synthetic_quickstart --output outputs/synthetic_quickstart
python -m examples.verify_synthetic --output outputs/synthetic_quickstart
```

`scripts.synthetic_fixture.make_npz` creates fictional five-node snapshots. The actual `hydro_tpc.model.HydroRebuild` class is optimized on 2012, 2013 and 2014 labels. Source-only observed concentrations define the robust median and scale. `hydro_tpc.target.load_features` excludes `labels` and `weights` when it loads 2015 target features. The example saves model and predictions, hashes the source and target NPZ, checkpoint and predictions, and writes `PREDICTION_LOCK.json`. The standalone NumPy verifier checks every hash before reading the target labels, then computes Macro-F1 and AP into `REPORT.json`.

The sample has four held-out candidates, so its score is a software demonstration only. The exact metric can change with supported PyTorch versions. A verifier error on a modified prediction or source file is expected. This example does not train the paper's ten-seed model, run the paper's baselines, or substantiate the paper's performance claims.
