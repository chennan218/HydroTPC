# Provenance of manuscript Table 4

`Table_4_Other_Targets.csv` transcribes the nine rows and four displayed numeric cells per row of manuscript Table 4 for Liaohe (59), the 688 frozen-estimator consistency replay and Yangtze (16,884). The figures are missing-view ten-seed means and sample standard deviations. Its complete transcription is **not** a new independent analysis.

The retained `HydroTPC_S3_688_GroupBootstrap_5000.json` provides ten per-seed Macro-F1/AP observations for GraphGPS (`global_topology_anchor`) and HydroTPC (`HydroTPC_scale_aware`) on the 688 replay. These support an independent check of their eight displayed mean/SD cells at three-decimal precision. `Table_S2_Class_and_AP.csv` agrees with the nine Table 4 AP means, but S2 itself is an aggregate transcription rather than raw target scoring. WLKS and the other Liaohe/Yangtze F1 and SD cells cannot be recomputed from published source/target labels. `python scripts/check_public_tables.py` labels this distinction in its output.

The 688 public prediction NPZs were regenerated under the audited frozen-target/expert-checkpoint replay and are not the missing historical prediction bytes. No public per-candidate target labels are released. See `PROVENANCE.md`, `../model_artifacts/README.md`, and `../docs/RESTRICTED_INPUTS.md`.
