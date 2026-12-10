# SimShift-Q — Milestone 21 reproducibility release candidate

Sudhamshu Dandu · University of Maryland · code and reproducibility release candidate

This directory is an isolated, provenance-preserving update to the original Phase 1 repository. `source/` contains the supplied V18 source snapshot with the three verified V18 patches and V19 release-candidate web lab installed; the historical source README is retained unchanged. The final manuscript, LaTeX sources and editorial drafts are deliberately withheld until the author approves publication. The existing Phase 1 paper in the repository is untouched. `evidence/` contains freshly reproduced V17-C statistical results, figures, and validation logs. No model was retrained and no simulator run was regenerated during packaging.

## Results

Independent confirmation: 1,248 simulations, 104 families, 44 physical settings. The primary test compares the guarded adjacency-free forecast and persistence over 20 physical settings matched across four five-router graphs excluded from fitting. Active-step MAE: 2.312359 vs 2.083625 pairs/bin (9.89% reduction; paired 95% interval for gain [0.143748, 0.308970]; 19/20 settings improved). The bootstrap uses 20,000 paired setting-level draws and fixed seed 31. Secondary results are descriptive and unadjusted. This is simulated static routing, single-request, at-most-five-router evidence, not validation on actual quantum hardware.

## 1. Verify and reproduce archived results (Windows PowerShell)

Obtain the original `SimShift-Q_V17B_Results.zip` separately. It is not included in the source tree. Its SHA-256 is `aefdb4fc69fee3081e4aaa72af26cffe67408e3d15a7aba8e4d7687b2b883c53`. Do not extract or modify it. Download it from the [published release](https://github.com/sdandu2/SimShift-Q/releases/tag/v1.0.0-rc.1). Verify its digest before using it.

From the repository root:

```powershell
$archive = (Resolve-Path "$HOME/Downloads/SimShift-Q_V17B_Results.zip").Path
py -3.13 -m venv .venv-v21-analysis
$py = ".\.venv-v21-analysis\Scripts\python.exe"
& $py -m pip install -r v21/requirements-analysis.txt
& $py -B v21/source/scripts/verify_v18_release.py $archive
& $py -B v21/source/analyze_v17c.py $archive --out v21-reproduced
```

The verifier checks the pinned provenance, 16 archived output hashes, and three exact source-file hashes. The analysis reproduces the primary statistic, paired bootstrap, seed aggregation, and risk AP/AUROC, then writes separate tables and figures. The analysis dependency versions were tested with Python 3.13.5 in a preinstalled Linux environment; the author subsequently completed the fresh-clone Windows archive analysis and clean Windows CPU frozen replay. On Linux use `python3.13 -m venv`, then `.venv-v21-analysis/bin/python` in place of `$py`. Never treat archive verification as a fresh simulation or model fit.

## 2. Source-only test profile

From `v21/source`, on Windows with Python 3.12:

```powershell
py -3.12 -B scripts/run_v18_clean_validation.py
```

This builds a temporary isolated environment using the recorded Windows version pins. It requires network access and package availability. The V18 clean Windows validation previously passed 333 tests, 39 deselected; this packaging pass also ran the source profile in an existing Linux Python 3.13.5 environment (333 passed, 39 deselected). The latter is not a fresh dependency installation. The 39 exclusions are explicitly listed in `source/research/v18/artifact_dependent_tests.json`. See `source/docs/V18_FINAL_VALIDATION.md` for dependency and platform caveats. The captured versions are not wheel-hash locks.

## 3. Run the research website locally

Requires Node >=22.13.0. From `v21/source/web/lab`:

```powershell
$env:SIMSHIFT_ARCHIVE = (Resolve-Path "$HOME/Downloads/SimShift-Q_V17B_Results.zip").Path
npm ci
npm test
npm run build
npm start
```

Open http://127.0.0.1:4190. The site serves archived results; network routing demonstrations are classical graph exercises. All 46 Node tests passed in Node 22.16.0 against the supplied archive. The release preparation script generates the npm lockfile on the publishing machine and tests the locked installation. Review the local validation results; a fresh browser audit is a separate deployment check. Do not claim deployment completion based on these tests.

## 4. Frozen inference reproduction (verified)

The [public frozen artifact bundle](https://github.com/sdandu2/SimShift-Q/releases/tag/v1.0.0-rc.1) includes 5,153 verified files across seven research directories, the SHA-256 manifest, environment metadata and restoration utility. The author restored the bundle from the public release and replayed V17-B in a fresh tagged checkout with newly installed Windows Python 3.12 dependencies and PyTorch 2.15.0+cpu. All three frozen seeds ran and all 16 decompressed evaluation outputs matched exactly. See [the clean replay guide](../docs/V21_FROZEN_REPLAY.md) for downloads, setup, comparison and limitations. The original smoke outputs are retained as required by the evaluator; smoke inference was not rerun in this replay. No simulation generation, training, recalibration or selection was performed.

## 5. Publication gates

- Keep the original Phase 1 Git history. The reviewed code-only update has been merged into main. Keeping the V18 source snapshot separate initially preserves its exact frozen source hashes and avoids conflicts with the Phase 1 package. A later consolidation into the root package requires a path-by-path compatibility audit and combined regression tests; it is not performed by this publisher.
- Inspect Git diff, licensing/redistribution rights, and secret scan before merge. No author-selected license is assumed.
- The 171 MiB V17-B ZIP and 265.87 MiB frozen bundle are published as release assets. Confirm redistribution rights and select reuse terms separately before a stable release.
- The pinned source verifier and the clean CPU frozen replay passed in separate author-run checkouts. Source-only tests and offline analysis are distinct from end-to-end simulation/training reproducibility.
- See `../docs/V21_PUBLICATION.md` for the clean-branch, licensing and release gates.

## GitHub Pages deployment

The same React lab can be hosted at https://sdandu2.github.io/SimShift-Q/ without a persistent Node server. In repository Settings → Pages, choose **GitHub Actions** as the source, then run **Deploy SimShift-Q research lab to Pages** on `main`. The workflow downloads the pinned public V17-B archive, checks its SHA-256 and the original 16 output and three source hashes, exports the read-only API to static JSON, builds with `/SimShift-Q/` as the base path, and runs desktop and mobile browser checks. Only the built website and derived public archive data are deployed. The frozen checkpoint bundle and withheld manuscript are not copied into Pages.

Static forecast playback includes every archived origin (16–45) for all 1,248 runs and all three training seeds, with each run served as a separate JSON file. The local API previously restricted origin selection to 16 and 45 even though the interface listed all 30; the web-only deployment update aligns the local API with the actual archived inventory. It does not modify the scientific evaluator or the original saved predictions. The export checks every window for the expected five steps, 12 model predictions and rolling-16 interval, and compares a sample of first, interior and last origins for each seed against the existing API.

For a local Pages preview (Node 22.16+, from `v21/source/web/lab`), set `SIMSHIFT_ARCHIVE` to the verified results ZIP, then run `npm ci`, `npm run build -- --mode pages --base /SimShift-Q/`, `node --experimental-strip-types --max-old-space-size=4096 export-pages.mjs`, and `npx vite preview --base /SimShift-Q/`. The normal `npm run build` / `npm start` workflow remains unchanged. The [GitHub Pages deployment](https://github.com/sdandu2/SimShift-Q/actions/runs/48455197704) passed on December 9, 2026 (US Eastern time), using Ubuntu 24.04 for Playwright compatibility. The author confirmed the [public lab](https://sdandu2.github.io/SimShift-Q/) loads and works. The workflow remains the reproducible deployment path.
