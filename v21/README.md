# SimShift-Q — Milestone 21 reproducibility release candidate

Sudhamshu Dandu · University of Maryland · code and reproducibility release candidate

This directory is an isolated, provenance-preserving update to the original Phase 1 repository. `source/` contains the supplied V18 source snapshot with the three verified V18 patches and V19 release-candidate web lab installed; the historical source README is retained unchanged. The final manuscript, LaTeX sources and editorial drafts are deliberately withheld until the author approves publication. The existing Phase 1 paper in the repository is untouched. `evidence/` contains freshly reproduced V17-C statistical results, figures, and validation logs. No model was retrained and no simulator run was regenerated during packaging.

## Results

Independent confirmation: 1,248 simulations, 104 families, 44 physical settings. The primary test compares the guarded adjacency-free forecast and persistence over 20 physical settings matched across four five-router graphs excluded from fitting. Active-step MAE: 2.312359 vs 2.083625 pairs/bin (9.89% reduction; paired 95% interval for gain [0.143748, 0.308970]; 19/20 settings improved). The bootstrap uses 20,000 paired setting-level draws and fixed seed 31. Secondary results are descriptive and unadjusted. This is simulated static routing, single-request, at-most-five-router evidence, not validation on actual quantum hardware.

## 1. Verify and reproduce archived results (Windows PowerShell)

Obtain the original `SimShift-Q_V17B_Results.zip` separately. It is not included in the source tree. Its SHA-256 is `aefdb4fc69fee3081e4aaa72af26cffe67408e3d15a7aba8e4d7687b2b883c53`. Do not extract or modify it. See the repository Releases page for the asset once published. Verify its digest before using it.

From the repository root:

```powershell
$archive = (Resolve-Path "$HOME/Downloads/SimShift-Q_V17B_Results.zip").Path
py -3.13 -m venv .venv-v21-analysis
$py = ".\.venv-v21-analysis\Scripts\python.exe"
& $py -m pip install -r v21/requirements-analysis.txt
& $py -B v21/source/scripts/verify_v18_release.py $archive
& $py -B v21/source/analyze_v17c.py $archive --out v21-reproduced
```

The verifier checks the pinned provenance, 16 archived output hashes, and three exact source-file hashes. The analysis reproduces the primary statistic, paired bootstrap, seed aggregation, and risk AP/AUROC, then writes separate tables and figures. The analysis dependency versions were tested with Python 3.13.5 in a preinstalled Linux environment; the proposed Windows venv installation itself was not executed here. On Linux use `python3.13 -m venv`, then `.venv-v21-analysis/bin/python` in place of `$py`. Never treat archive verification as a fresh simulation or model fit.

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

## 4. Original experiment reproduction — still requires original artifacts

Restore the actual sealed `results/benchmarks/v16_reference_frozen/` (lock plus exact 291-file snapshot, including six neural checkpoints and HistGB) and `data/v17_confirmation/` (original plan, lock, completion and family files) into `v21/source/`. Also preserve the V16 development data, V15 reference, smoke data/archive and original dependency/OS records for upstream development and smoke checks. Do not regenerate the original lock or replace a frozen output to make a check pass. Restore trusted serialized models only. Verify the full and smoke data as described in `source/docs/V17A_CONFIRMATION.md` and `source/docs/V17B_FROZEN_EVALUATION.md`.

From `v21/source` in the original compatible environment, the intended existing commands are:

```powershell
python -B scripts/freeze_v16_reference.py verify
python -B scripts/run_v17_confirmation_dataset.py verify
python -B scripts/run_v17_frozen_evaluation.py audit
```

The exact commands and required stages are defined by the existing scripts and protocols. For a full replay, use a separate working copy with the sealed inputs and no conflicting output directory; the evaluator checks the frozen smoke evaluation first. Never tune on confirmation data. The required original artifacts were not supplied here, so this gate is open. The previously reported 372 full-suite passes were not repeated.

## 5. Publication gates

- Keep the original Phase 1 Git history. The publisher adds `v21/` on a new branch of the existing repository, leaving main unchanged until review. Keeping the V18 source snapshot separate initially preserves its exact frozen source hashes and avoids conflicts with the Phase 1 package. A later consolidation into the root package requires a path-by-path compatibility audit and combined regression tests; it is not performed by this publisher.
- Inspect Git diff, licensing/redistribution rights, and secret scan before merge. No author-selected license is assumed.
- Publish the 171 MiB V17-B ZIP as a GitHub release asset rather than a normal Git blob. Publish the original sealed input/checkpoint bundles only after checking redistribution rights and hash manifests. Update public artifact links after uploads are confirmed.
- The pinned source verifier must still pass after cloning the repository and downloading the release asset. Source-only tests and offline analysis are distinct from end-to-end simulation/training reproducibility.
- See `../docs/V21_PUBLICATION.md` for the clean-branch, licensing and release gates.
