# Third-party software

This repository contains the authors' HydroTPC source and adapters. It excludes the original `upstream/` snapshot directories. The upstream repository names, source commits and private snapshot file digests are frozen in `config/UPSTREAM.json`; the shorter `config/UPSTREAM_PUBLIC.json` is an index. These records do not grant permission to redistribute upstream files.

Official SubGNN, GLASS, S2N/WLKS, GraphGPS and PyGCN sources should be obtained from their respective upstream owners at the pinned commits if undertaking a permitted baseline reproduction. `gpen_author` was provided by an author from a separate PGLEN source archive and has no verified public repository URL; that baseline cannot be reconstructed from this repository alone. The `mlp` adapter points to the upstream GLASS implementation. Dependencies and licenses are controlled by their original owners.

Baseline commands in `hydro_tpc/` and `scripts/` may refer to `upstream/`. They will fail until the correct third-party code and original inputs are placed according to the frozen protocol. The synthetic example uses none of those packages.
