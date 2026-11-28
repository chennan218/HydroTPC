# Installation

Use Python 3.10–3.12. The example requires NumPy and PyTorch and runs on CPU. The tested example environment was Python 3.12, NumPy 2.3.5 and `torch 2.5.1+cpu` on Linux. This test environment is not asserted to be the frozen GPU training environment for the manuscript. The formal `requirements.txt` is a historical list of package names, not a reproducible environment lock. Do not infer specific formal-run versions for NumPy, pandas, SciPy, scikit-learn, or PyTorch from this unpinned list; the archived compute profiles identify only the versions observed there.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m examples.synthetic_quickstart --output outputs/synthetic_quickstart
```

If your platform requires a specific PyTorch wheel, install the compatible PyTorch CPU build first using official PyTorch instructions, then install `numpy`; run the example with the same interpreter. `requirements-demo.txt` expresses compatible ranges and is not an exact environment lock. Install `pytest` separately to run the tests.

The released computational profiles record Python 3.9.23, PyTorch 2.4.1+cu118, and an NVIDIA GeForce RTX 3090. These are archival environment observations, not proof that every source experiment used an identical image. For the original formal experiment, see `requirements.txt` and `scripts/setup_deps.sh`; the latter assumes a pre-existing matching PyTorch/CUDA installation and separately obtained official upstream baselines. Formal training additionally requires four source NPZs, a target NPZ, model checkpoints and its frozen GPU protocol. Dependencies alone cannot recreate unavailable inputs.
