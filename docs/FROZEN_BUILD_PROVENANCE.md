# Frozen first-target build report provenance

`../config/FROZEN_BUILD_REPORT.json` is the exact original-byte report recovered from two archival locations (the 7 November 2026 four-source gate and first-target build); both copies have the same SHA-256, `1ee25375a1fd490953d1c99a763234fbd66898da45a4052f6703e95912773ea1`. That digest was already fixed in `../config/SOURCE_TARGET_LOCK.json` before this addendum. Its target NPZ digest `51e4c671bff484db2ddd9910836b8c0b37a3cbac3b442753d5fba9595f39d379` matches the byte-preserved private archive and the public lock.

The report records a successful Stage 2 geometry replay and source-split-guarded 2015 label counts of 88 positive and 47 negative among 135 candidates, agreeing with public Table S2. The 2015 Stage 3 preliminary counts (92 positive, 48 negative, 33 groups) refer to a different stage; they must not be substituted for the guarded 135-candidate set or the 30 overlap groups in Table S2.

The historical-use field remains `REVIEW_REQUIRED`: compressed and other prior model/target use was not exhaustively audited. Its stated shared `MAIN_BAS` and `MAIN_RIV` relationship with an earlier PGLEN target must not be represented as proof of independent catchment history. The report includes aggregate counts and hashes, not source/target NPZ inputs, per-candidate labels, raw water-quality observations or a reproduced score. A full public numerical rerun remains unavailable without the separately controlled inputs and complete run protocol.

This is a post-v1.0.0 provenance addition on the repository's `main` branch. The original `v1.0.0` tag and release asset are unchanged.
