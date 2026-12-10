# V12 post-hoc diagnostic protocol (additive code update)

Run `python scripts/analyze_v12_results.py` from the SimShift-Q project root after the **single frozen V12 evaluation** has completed. This script **reads** the six archived V12 output files under `results/benchmarks/v12_ood_test/`, `data/processed/dataset_v12_ood/test_run_manifest.csv`, and the existing freeze provenance. It **does not call SeQUeNCe or import PyTorch/LightGBM or train any model**.

Default output: `results/diagnostics/v12_ood_analysis/` (new directory only; refuses to overwrite). It contains `REPORT.md`, input SHA256 hashes, CSV tables, and standalone PNG charts. To rerun or change a *descriptive* threshold, specify `--output results/diagnostics/v12_ood_analysis_2` (or another new name). The original V12 result directory and frozen model files are never edited.

Outputs:

- `cohort_scores.csv`: equal-weight full-run metrics for parameter-shift and joint-shift cohorts.
- `delay_scores.csv`, `coherence_scores.csv`, `request_size_scores.csv`, `link_length_scores.csv`: descriptive per-setting run averages; request-size/link-length differences are confounded with seed family and should not be treated as causal.
- `horizon_scores.csv`: mean of per-run errors by horizon step; steps are not independent observations.
- `paired_diagnostics.csv`: exploratory 2,000 family-resample percentile intervals within and across cohorts, for models versus frozen PatchTST and HistGB versus LightGBM/Ridge; resample unit is the seed family and all its paired 12 conditions. All comparisons are **post hoc and unadjusted for multiple looks**.
- `zero_delivery_runs.csv`, `zero_delivery_summary.csv`: mean predicted pairs and rate above an **exploratory, configurable 0.5 predicted-pair threshold** on scheduled-active window steps of entire zero-throughput *runs*. These are **not** calibrated detection metrics or independent per-step hypotheses.
- `example_selection.csv`: deterministic median PatchTST error run per cohort × throughput regime. PNG examples plot **only horizon step +1** and therefore do not average overlapping multi-horizon predictions into one hindsight-enhanced line.
- PNG plots numbered `01_`–`08_` include overall/cohort MAE, family-bootstrap intervals, delay/coherence sensitivity, zero-throughput metrics, horizon errors, request-size/link-length descriptive associations, and example forecasts.

## Reproduction

```powershell
cd "C:\Users\sammy\Projects\SimShift-Q"
Expand-Archive "$HOME\Downloads\SimShift-Q_V12_Diagnostics_Patch.zip" . -Force
python -m pytest -q tests
python scripts\analyze_v12_results.py
```

Requires existing project dependencies (numpy, pandas, matplotlib). The script validates input presence, matching 360-run provenance/manifest, all five model/run pairings, forecast steps, and frozen result integrity before writing.

## Interpretation

The analysis is **descriptive inspection of a test set whose outcomes have already been seen**. It does not make a new held-out comparison or establish model superiority outside V12 conditions. Further model tuning based on these reports must use a separately frozen future test (V13 or later). Future-schedule gating and known delay/memory covariates are assessed as available-at-origin signals, not as future outcomes. All results remain specific to the three-router SeQUeNCe system.
