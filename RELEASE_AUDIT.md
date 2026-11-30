# Pre-submission public repository audit (27 November 2026)

## Verified

- The source snapshot was checked against the immutable author archive, and its original-byte archive SHA-256 is recorded in `PUBLIC_RELEASE_MANIFEST.json`.
- All 39 core files listed in `config/SOURCE_CODE.json` matched the frozen SHA-256 entries and have not been altered in this audited release.
- The CPU synthetic example executes the real HydroRebuild forward path, locks predictions before target scoring, and the ten included tests passed in the audit environment.
- S3's 8 rows and S4's 5 rows were verified against the included aggregate JSONs using `scripts/check_public_tables.py`.

## Reproducibility limits

- The numerical paper experiments cannot be fully rerun from this package alone: original source/target NPZs, some baseline checkpoint sets and upstream implementations, the original `config/FROZEN_BUILD_REPORT.json`, and complete run protocols remain absent. This release includes 20 matched expert checkpoints and 100 prediction files/locks. See `docs/RESTRICTED_INPUTS.md`.
- S2 is an aggregate table without its candidate-level input NPZs; S3 and S4 checks confirm table transcription, not new bootstrap draws or new GPU timings.
- The historical 688 raw prediction bytes remain unavailable; the audited replacement is a new frozen-target/checkpoint replay. Do not relabel it as recovery of the original bytes.
- Source configuration and target-builder records contain integer station and river-reach IDs. No raw measurement arrays or target labels are bundled.
- The inherited `evidence/compute/SHA256SUMS` was stale for `multiscale_compute_summary.json`; the revised release excludes that old sidecar and hashes its actual current bytes in `PUBLIC_RELEASE_MANIFEST.json`.
- At packaging time no public repository URL or DOI had been assigned. Publish the extracted source tree, never just this ZIP, then insert its actual public URL in the manuscript. Add an archive DOI only if one is actually issued.
- The weights and predictions are exact byte-preserving copies of author experiment outputs. All 20 weight hashes, 100 prediction hashes and lock relationships passed `python scripts/verify_model_artifacts.py`.

The synthetic software demonstration is not a validation of manuscript performance. Publish this extracted source tree under the repository name `HydroTPC`; the URL will exist after the GitHub push.

## Final packaging addendum

- `results/Table_2_Main_Results.csv` transcribes all eight manuscript Table 2 rows. Released per-seed JSON independently supports the two GraphGPS/HydroTPC missing-view rows only; S2 cross-checks three missing-view AP means. The remaining cells are not independently recalculated from this public package.
- The repository and citation titles now match the submitted manuscript's use of “Identification.” Frozen core source bytes and results were not changed.
- Historical 688 prediction digests were retained in the legacy threshold report according to the audit script, but their bytes have not been recovered in the examined materials. Do not infer from absence alone that the historical predictions were never saved.
- Manuscript Table 4 now has a nine-row transcription and a separate partial evidence check: two 688 rows from retained per-seed aggregates and nine AP means against S2 (S2 itself is an aggregate transcription). Other Table 4 cells remain transcription-only.
- Ten released first-target WLKS prediction files were byte-identical across seed labels, supporting the reported zero between-seed variation without supplying target labels for rescoring.

## Post-release provenance addendum (30 November 2026)

Two recovered first-target build reports proved byte-identical; the recovered file is now present as `config/FROZEN_BUILD_REPORT.json`, with the digest already specified by `config/SOURCE_TARGET_LOCK.json`. Its `stage2_geometry_replay` is `PASS`, while `history_status` remains `REVIEW_REQUIRED`; see `docs/FROZEN_BUILD_PROVENANCE.md`. The original input NPZs and complete experimental dependencies remain absent. This addition does not alter the v1.0.0 tag.

## v1.0.1 source snapshot

The current update combines the recovered report with the public-repository address in `CITATION.cff` and corrected publishing instructions. The source tree passes `PUBLIC_RELEASE_PASS 349 files`. Cite the new v1.0.1 release only after its tag is created from this verified commit. The v1.0.0 tag and its original release asset remain unchanged.
