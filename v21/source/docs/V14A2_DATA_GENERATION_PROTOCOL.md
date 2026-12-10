# SimShift-Q V14-A2 — Versioned development-data generation protocol

## Scientific role and boundary
This stage is **training/validation data only**, never a prospective test, and does **not** train or select models. The previously examined V12/V13 test outcomes cannot enter training, validation, normalization, threshold selection, or model selection. V13's two locks and source/checkpoint files must stay unchanged.

## Fixed design
The original V14-A deterministic proposal is unchanged: SHA256 `64ecc84229b8506a1ecf639b97531c331f04ac453bc7c607839a9f385b6e9a24`. There are 48 train scenario families (576 runs), 8 in-range validation families (96 runs), and 8 shifted validation families (96 runs). Each independent seed-defined family receives all 3 signaling delays × 4 coherence lifetimes. Train link lengths × memory allocations cover all 42 combinations with additional balanced replication.

Simulation: SeQUeNCe three-router chain; 250ms duration, 5ms bins, 50 bins; 16 historical bins and five forecast bins provide 30 overlapping windows per run. The V13 feature-enrichment functions are reused as-is, including the known signaling-delay feature. Known network configuration, delivery history, and request schedule must be kept separate for future feature ablations.

## Lock and integrity

1. `plan` verifies the existing V14-A seeded plan; does not read simulator outcomes.
2. `seal` verifies V13-D and V13-E locks, verifies the V14-A metadata audit, fails if V14 raw outcomes already exist, and **once** records SHA256 hashes of all relevant configuration, simulator, feature, and V14 runner source. A seal cannot be overwritten.
3. `verify` fails if any locked file has changed. This also protects V13-E provenance.
4. `generate` resumes by reusing raw traces that match their exact simulator config. A partial run leaves a progress CSV only; it cannot produce a completed dataset or fit a model.
5. A full 768-run generation writes cohort-specific manifests and a SHA256 ledger for **2,307 trace/manifest files**. After generation, the ledger is never overwritten.
6. `check-traces` validates the entire ledger, scenario metadata, delivery totals, raw/derived trace lengths, known covariates and seed-disjoint splits.
7. `report` writes *descriptive* split-level data QA. It does not fit a model or imply held-out generalization.

All new V14 data are stored under `data/v14_development/` plus unique names under `data/raw/`. The generation lock lives in `results/benchmarks/v14_generation_lock/`; QA in `results/benchmarks/v14_development_data/`. The V13 freeze and its test trace ledger remain untouched.

## Commands

```powershell
python -m pytest -q tests
python scripts\run_v14_data.py plan
python scripts\run_v14_data.py seal
python scripts\run_v14_data.py verify
# Next, only after verifying the lock:
python scripts\run_v14_data.py generate
python scripts\run_v14_data.py check-traces
python scripts\run_v14_data.py report
```

The optional `generate --limit 12` can smoke-test exactly one seeded scenario family before completing the run with `generate` without a limit. This is **real V14 development simulation data**, not a synthetic fixture, and is cached on subsequent generation. A complete dataset has 768 runs, 64 families and exactly 2,307 integrity-protected manifest/trace files. Do not run `seal` again once it succeeds.

## Future V14-B safeguards
Fit normalizers on V14 *train* only. Preserve complete families in model selection and uncertainty estimates. Report active-only, functioning, zero-throughput and overall MAE. Keep V14 validation as development data and create a fresh independent future evaluation after model selection.
