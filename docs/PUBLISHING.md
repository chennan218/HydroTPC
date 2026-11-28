# Publish the HydroTPC repository

The ZIP is a transport package. Extract it before publishing: the journal software repository must expose the source tree, not only one compressed file. This package has no GitHub URL or DOI until you create the public repository and an archive issues one.

In PowerShell, after extracting the ZIP and entering its top-level directory:

```powershell
cd D:\HydroTPC
python -m examples.verify_release
git init
git add .
git commit -m "Initial HydroTPC submission source and synthetic example"
git branch -M main
# Create an empty PUBLIC repository in your own GitHub account, then replace OWNER below.
git remote add origin https://github.com/OWNER/HydroTPC.git
git push -u origin main
git tag v1.0.0
git push origin v1.0.0
```

Pushing a tag does not by itself create a GitHub Release. In the public repository, open **Releases → Draft a new release**, select the existing `v1.0.0` tag, and publish the release. Only after that page exists should the manuscript call it “release v1.0.0”. This HydroTPC version is independent of the PGLEN repository's version.

After a real public URL exists, put that exact URL and commit/tag in the manuscript's code availability statement. `CITATION.cff` identifies this prepared source snapshot as version 1.0.0; its repository-code and date-released fields are intentionally omitted until the public release actually exists. A Zenodo DOI is optional and must not be invented. Add a DOI only after an archive issues one. Verify the public repository renders the English README, LICENSE, `examples/`, `hydro_tpc/`, `config/`, `model_artifacts/`, `results/`, `evidence/compute/` and `docs/` as separate files. Keep third-party upstream snapshots and external source/target NPZs out of this repository; their acquisition and terms are documented in `DATA_AVAILABILITY.md` and `THIRD_PARTY_NOTICES.md`.
