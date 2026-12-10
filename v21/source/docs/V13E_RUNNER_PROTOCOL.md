# V13-E: one-shot prospective confirmation runner

**This protocol is locked only when `seal` is called, before any V13 test trace generation.** The V13-D model bundle and frozen scenario plan must already be verified. This is *fresh-seed confirmation of a grid informed by V12*, not preregistration of the entire exploration process. Never tune, refreeze or patch V13 prediction code after V13 data have been generated.

## Reuse and separation

- Adds files only. Does not alter V13-D `v13_freeze.py`, frozen checkpoint hashes, V9/V11/V12 data or the presentation.
- `plan` is metadata-only; `seal` refuses if any V13 test trace or output exists. A second runner SHA256 ledger covers `v13_confirmation.py`, this protocol and its CLI. `verify` checks both freeze and runner locks.
- `generate` uses `run_or_load` with exclusive writes, SeQUeNCe, 40 independent seed families × 12 conditions = 480 runs. Re-running it reuses validated existing traces and refuses inconsistent cached raw data. Derived traces contain **all 12 V9 input columns**, explicitly adding known signaling delay, coherence, request size, link length and trailing past means.
- Raw and derived traces are kept under `data/raw/` and `data/v13_confirmation/`, with a complete run manifest outside the historical `data/processed` seed scan. Only after all 480 are complete is the manifest and SHA256 trace ledger finalized. `check-traces` verifies exact manifest/feature/raw file hashes.
- `evaluate` is an atomic, single-write frozen analysis; it rejects existing `results/benchmarks/v13_confirmation_test`. It never trains, calibrates, or modifies checkpoints, V13-D freeze data or observed V13 traces. It runs on CPU to avoid platform-dependent GPU inference changes.

## Frozen outcomes

Primary model `histgb_condition__attenuate_0p5`; predeclared references `frozen_patchtst_v9` and `histgb_condition`. Joint-shift MAE comparisons use all 12 matched conditions, equal run weight within each of the 20 joint-shift seed families, 2,000 seed-family bootstrap repetitions with seed 31, positive gain favoring primary.

Other frozen models: `histgb_condition__attenuate_1p0`, `lightgbm_condition`, `ridge_condition`, `patchtst_condition`, `schedule_gated_average`. The frozen V9 transformer is a **historical feature-limited reference**, not architecture-matched to the new condition-aware models.

Secondary outcomes: full/active MAE; functioning/zero-throughput MAE; active-bin predictions >0.5 in zero-throughput runs; calibration Brier on **eligible windows (at least two active future bins)**, grouped by run; forecast horizon MAE and signed bias. Overlapping windows are not independent replicates. Realized future deliveries are used only for evaluation and zero-label derivation, never model inputs.

## Operation (PowerShell from project root)

```powershell
python -m pytest -q tests
python scripts\freeze_v13.py verify
python scripts\run_v13_confirmation.py plan
python scripts\run_v13_confirmation.py seal
python scripts\run_v13_confirmation.py verify
python scripts\run_v13_confirmation.py generate
python scripts\run_v13_confirmation.py check-traces
python scripts\run_v13_confirmation.py evaluate
```

To exercise resumability before the full set, use `python scripts\run_v13_confirmation.py generate --limit 1` **only after `seal`**; this uses the *first real planned test scenario* and is **not a substitute for the full generation**. Do not inspect the partial output to select or alter models. Then run `generate` without the limit to complete the full set.

**Operational note:** Artifact integrity relies on SHA256 and immutability checks, not on an access-control system. Do not use untrusted `joblib` checkpoint files, as loading pickle-based formats executes code. Preserve the entire frozen bundle, runner lock, trace ledger, and evaluation provenance for the manuscript.
