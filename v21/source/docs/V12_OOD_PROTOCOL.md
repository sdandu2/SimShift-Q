# SimShift-Q V12: Frozen out-of-distribution evaluation

**Status:** Predeclared protocol and implementation, **not experimental results**. Do not change the grid or hyperparameters after `freeze`. The files in this patch supplement, not replace, V11 and notebooks 01–15.

## Research question

Does the small V9 validation advantage of tree-based forecasting over the PatchTST-derived model persist when **all candidates are evaluated on exactly the same new simulator runs**, including operating conditions outside V9 training?

## Fixed task and candidates

- Three-router SeQUeNCe 1.3.1, completed end-to-end deliveries, 5-ms target bins.
- 16 observed bins (80 ms) predict five future bins (25 ms).
- Identical observed-history channels and known future request schedule for Ridge, HistGB, LightGBM and the frozen coherence-aware PatchTST checkpoint.
- **Ridge** (alpha 10), **HistGradientBoosting** (5 separate heads), **LightGBM** (5 separate heads). All fitted on **V9 TRAIN only** with fixed v0.2 hyperparameters.
- Existing `coherence_aware_v9` PatchTST checkpoint (selected during V9 development; never re-trained).
- Training-calibrated schedule-gated moving average. No model receives future realized entanglement counts.
- The v0.2 **DLinear-inspired** development prototype is not included here, because its existing interface returns validation predictions instead of an independently frozen checkpoint. It can enter a future **new** test protocol once its weights are frozen. Similarly, TimesFM and Chronos are *not yet tested* by this release.

## Newly predeclared evaluation

We use seed-defined **paired scenario families**. For each seed, request timing, memory size and link length remain fixed while signaling delay and coherence change.

| Cohort | Scenario seeds | Families | Paired delay × coherence grid | Runs |
| --- | --- | ---: | --- | ---: |
| `parameter_shift` | 25000–25019 | 20 | 3 × 4 | 240 |
| `joint_shift` | 26000–26009 | 10 | 3 × 4 | 120 |
| **Total** | | **30** | | **360** |

- Delays: **0.15, 0.35, 0.65 ms**, none in V9 training; 0.65 ms is beyond the V9 train maximum 0.4 ms.
- Coherence: **2.5, 4.5, 6 ms** plus long-memory **10 s** control. Intermediate values are held out from V9 training; the 10-s value is a *matched control*, not itself OOD.
- `joint_shift` also changes memory requests to **2, 7, 8** and links to **0.75, 2.5, 3 km**, outside the V9 training choices. These are *simulator-parameter shifts within the same topology*, not a new network topology or simulator transfer.
- Request windows remain physically ordered and within the 250-ms horizon.
- Smoke-test seeds 24000 are separate and **excluded** from model evaluation.

This is a predeclared evaluation going forward, **not prospective proof that previous V9/V11 exploratory choices were independent**.

## Reproduction workflow (Windows PowerShell)

Use the existing SimShift-Q project virtual environment. Restore the GitHub `v0.1.0` research data ZIP if V9 train manifests and raw feature traces are absent.

```powershell
python -m pip install -r requirements-benchmarks.txt
python -m pip install -e .
python -m pytest -q tests
python scripts/run_v12_ood.py plan
python scripts/run_v12_ood.py freeze
python scripts/run_v12_ood.py smoke
python scripts/run_v12_ood.py generate
python scripts/run_v12_ood.py evaluate
```

The `generate` stage can be restarted after interruption: it validates and reuses existing raw simulations. The `evaluate` stage refuses to run until **all 360** test traces have a complete validated manifest. It also refuses to silently overwrite a previous evaluation. Once the freeze exists, hashes of the plan, model artifacts and critical source files must match or evaluation stops.

## Statistics and reporting

Primary endpoint: **equal-weight mean of complete-run MAE** (pairs per 5-ms bin); do not treat 5-step overlapping windows as independent replicates. Additional: active-bin MAE, RMSE, signed bias, functioning/zero-throughput MAE, separate cohort summaries. Paired bootstrap: **2,000 stratified, scenario-family resamples**, preserving all 12 conditions for each seed and cohort, with a reported 95% percentile interval for MAE gain vs the frozen V9 PatchTST.

Weights are per run, not per delivery; reporting the separate zero-throughput and functioning cohorts is required because network collapse can artificially reduce MAE. `gain_mae > 0` means the candidate's error is **lower** than the PatchTST error. Use this as a predeclared validation of shortlisted models, not a universal SOTA claim. Any model selection or new architecture developed after inspecting V12 results requires a different reserved future test set.

## Files and integrity

- Config: `configs/v12_ood.yaml`
- Frozen models and provenance: `results/benchmarks/v12_frozen/` (not automatically committed)
- Manifest/traces: `data/processed/dataset_v12_ood/` and `data/raw/`
- Final results: `results/benchmarks/v12_ood_test/` with scores, per-bin predictions, confidence intervals, and provenance.

Keep test files private until the evaluation has been completed. Never upload raw notebooks containing local secrets. Models serialized with `joblib` and PyTorch should only be loaded from trusted sources.
