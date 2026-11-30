# Formal experiment inputs not included in the public repository

This is an explicit inventory of dependencies absent from the public package, not a suggestion to regenerate hashes or treat synthetic outputs as paper evidence.

| Input | Why the frozen commands need it | Public status |
| --- | --- | --- |
| `data/CN_PEARL_RIVER.npz`, `CN_TAIHU_NETWORK.npz`, `CN_YELLOW_RIVER.npz`, `CN_YISHUSI_NETWORK.npz` | Source training and normalization | Original target/source data are held in the private evidence package, with SHA-256 in `config/DATASET.json` |
| `data/CN_HYBAS_4060667920.npz` and other frozen targets | Historical first target and other reported evaluations | Restricted data; published digests in frozen configs and result provenance |
| `config/FROZEN_BUILD_REPORT.json` | `main.py check-data` structural provenance check | Exact report now included; its frozen hash matches `config/SOURCE_TARGET_LOCK.json`. See `docs/FROZEN_BUILD_PROVENANCE.md`. Original input NPZs remain restricted. |
| `results/first_basin.tar.gz` | `main.py audit-results`, historical ablation comparison | Locked predictions and labels are in the private archive, not public |
| Historical first-target baseline checkpoint set and exact target labels | End-to-end retraining or full numerical scoring | Still in the author evidence; 20 matched HydroTPC/GraphGPS experts and 100 locked prediction files are included separately under `model_artifacts/` |
| `upstream/` SubGNN, GLASS, S2N/WLKS, GraphGPS, PyGCN, GPEN-author source | Official baseline adapters | Not redistributed; use upstream commits and licenses in `config/UPSTREAM.json`; GPEN author file has no verified public URL |
| Original PyTorch/CUDA and geometric dependencies | Match archived neural runs | `scripts/setup_deps.sh` assumes an existing CUDA-compatible environment; see `docs/INSTALL.md` |
| Historical supplement preregistration with absolute server paths | Original supplement source and target location references | Not bundled; the public `supplement/scripts/` is analytical source only |

The public `hydro_tpc/` tree preserves all 39 source-file SHA-256 values in `config/SOURCE_CODE.json`. The missing assets prevent a full end-to-end numerical reproduction from this repository alone. Aggregate S3/S4 consistency can be checked with `python scripts/check_public_tables.py`; the toy model can be run independently. Any authorized full replay should use the private immutable bundle and verify its hashes before mounting files into these paths.

## Disclosure requiring author review

The frozen configuration `config/HYDROTPC_EXTERNAL_INDEPENDENCE_4060667920.json`, `scripts/build_target/FROZEN_STAGE2_AUDIT.json`, and two baseline target definitions in `scripts/build_target/original/stage2.py` include integer monitoring station identifiers and hydrological reach IDs. They document the released workflow; raw measurements and per-candidate records are absent. External source datasets retain their own terms. The archived provenance hashes were not rewritten.
