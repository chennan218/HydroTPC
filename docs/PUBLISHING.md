# Publishing the 30 November 2026 provenance update

The public repository already has a v1.0.0 release. This update adds the original-byte first-target build report and its provenance explanation. Upload the eight files in the accompanying update ZIP to their existing paths on `main`, replacing files with the same names. Do not upload the ZIP as a repository file or alter the v1.0.0 tag.

After all eight files are committed, download the repository source ZIP from `main` and run `python -m examples.verify_release` from its root; the expected output is `PUBLIC_RELEASE_PASS 349 files`. Then create a **new** GitHub Release with tag `v1.0.1`, target `main`, title `HydroTPC v1.0.1`, and label `None` (not pre-release). Confirm the release tag commit equals the checked `main` commit. GitHub provides source ZIP and tar.gz automatically. A separately attached ZIP is optional.

Update the manuscript's code repository and code availability statements to cite `https://github.com/chennan218/HydroTPC/releases/tag/v1.0.1` and its verified file count. Do not say v1.0.0 contains the new report. If v1.0.1 has not been published, keep the manuscript citation at v1.0.0 and do not claim the addendum is in that tag.

The report's `history_status` is `REVIEW_REQUIRED`; this update supplies neither restricted source/target NPZs nor full independent rescores. `CITATION.cff` has the real repository address and prepared version. Add `date-released` only after confirming the actual v1.0.1 publication date. Add a DOI only after one is issued by an archive.
