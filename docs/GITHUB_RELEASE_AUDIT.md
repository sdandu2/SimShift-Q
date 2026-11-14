# SimShift-Q v0.1.0 release audit

**Prepared:** 2026-11-14  
**Source:** user-provided `SimShift-Q(1).zip`  
**Status:** curated release candidate; not yet a published GitHub repository.

## Included in the code repository

- Original numbered notebooks `01_...` through `15_...` with outputs intact.
- Original simulation, data, forecasting and evaluation source modules, configs and tests.
- Original research manuscript (Word), protocols, project references and research documentation.
- All small trained checkpoint artifacts and their preserved V11 provenance metadata.
- Original figures and final V11 per-run metrics, plus V9 training scaler and split manifests.
- Two representative V11 processed traces in `examples/`.
- Updated README, practical dependency setup, reproducibility documentation and verification script.

## Excluded from GitHub history

- `.venv/` and caches: platform-specific binaries, rebuildable via dependency installation.
- Thousands of bulk simulator CSV/JSON files and derived intermediate datasets: provided in separate research-artifacts ZIP.
- Large older `window_predictions.csv` and diagnostic arrays: provided in companion ZIP.
- Local lock files and stale `*.egg-info`/`__pycache__`.

## What was checked

- The existing 15-test-file suite passed **91 tests** in the audit container (`PYTHONPATH=src pytest -q tests`).
- Python files compiled without syntax errors.
- V11 `run_scores.csv` holds 1,200 rows (four methods × 300 runs), covering 20 seeds and 15 conditions.
- Recomputed mean MAE: two-stage 0.935644; direct coherence-aware 0.955593; schedule-gated moving average 1.754807; always-zero 3.423800.
- V11 source checkpoint hashes (three model artifacts) and V9 scaler hash matched the metadata.
- Basic source/notebook/log text scan found no common token or private-key signatures; this is not a complete security guarantee.

## Open items before a public GitHub release

- **Licensing:** choose an explicit open-source license; no license was assigned on the author's behalf. Check SeQUeNCe example attribution and third-party code obligations.
- **Local clean-run verification:** confirm installation and a fresh simulator/prediction run on the author's Windows computer. The audit container did not have the SeQUeNCe `sequence` package installed.
- **Research asset hosting:** upload the separate data ZIP as a versioned GitHub Release asset or to a reproducibility data repository; document its checksum and stable download URL.
- **Publication policies:** check target venue's anonymity and prepublication policies if conference submission is planned.
- **SOTA benchmarks:** TimesFM, Chronos, TFT, etc. are future research work and are not claimed here.
