# SimShift-Q v0.2 — Baseline development protocol

## Scientific question

Does a PatchTST-derived transformer provide predictive value over *configuration-aware* linear and tree-based forecasters when both receive the same available past observations and planned future request schedule? Our Phase 1 manuscript showed that the 0.020 MAE gap between the two-stage and direct transformer on V11 was statistically uncertain, and that the direct predictor behaved better on zero-throughput runs.

This initial milestone implements a development benchmark. **It does not produce a new held-out V11 or state-of-the-art result.** In particular, do not cite the output MAE values beside the V11 paper table: the two experiments use different splits, and the V9 validation is part of model development.

## Models

| Method | Features | Fitting |
| --- | --- | --- |
| Schedule-gated moving average | Past delivered counts + planned request mask | Cold-start active rate fitted on V9 *train* traces only |
| Ridge | Selected 16-step observed history + 5-step known schedule | Fixed `alpha=10` using V9 train |
| Histogram gradient boosting | Same flattened feature vector | Five fixed-configuration regressors, one per prediction horizon |
| LightGBM | Same flattened feature vector | Five fixed-configuration regressors, one per horizon |
| DLinear-inspired covariate model | Same selected history channels + schedule | 5-step trend/seasonal linear heads + trained fusion; selected epoch on validation. **Not an official DLinear reproduction.** |
| Frozen coherence-aware PatchTST V9 | Same selected channels + known future schedule | Phase 1 saved checkpoint, **no retraining**. Checkpoint was originally chosen on V9 validation. |

The selected input channels match Notebook 13's coherence-aware transformer: delivered pairs, the three router nonraw-memory fractions, trailing-three delivery mean, known signaling delay and log coherence. Future-known information consists of the planned request-active flag and signed times to planned start/end. **Future realized deliveries, expirations and completed-run total counts are not predictor inputs.**

All models forecast 5 bins from 16 prior bins, convert predictions to original pair counts using the *frozen* V9 training-only scaler, clip negatives, and set forecasts to zero outside scheduled active periods. DLinear-style and tree models are tuned with fixed hyperparameters for this first stage (DLinear uses validation for early stopping).

## Data isolation

- V9 training: **48 runs from four scenario families** (seeds 14000–14003).
- V9 validation: **24 runs from two scenario families** (seeds 15000–15001).
- V9 test: **not opened by the v0.2 development code**.
- V11: **not opened by the v0.2 development code**. The archived 300-run table remains unchanged.

Input normalization is recomputed from V9 training only and verified against the archived `scaler.json`. The runner fails if the expected training/validation manifest and feature trace files have not been restored from the separate GitHub release ZIP.

## Execute (Windows PowerShell)

From an activated Python 3.12 environment in the *repository root*, after expanding the research artifacts ZIP:

```powershell
python -m pip install -r requirements-benchmarks.txt
python -m pip install -e .
python scripts/run_v02_baselines.py
```

For a short smoke run, use `--quick`. To exclude optional LightGBM, use `--methods ridge,histgb,dlinear_covariate,frozen_patchtst_v9`.

The runner writes `run_scores.csv`, `summary.csv`, `predictions.csv` and `metadata.json` into `results/benchmarks/v02_v9_development`. The metadata includes the precise seeds, split, methods and quick-mode flag. Nothing overwrites Phase 1 checkpoints or the original notebooks.

## How to interpret the numbers

The 24 validation runs share only **two independent scenario-family seeds**. Overlapping forecast windows must not be used as independent significance-test samples. A lower validation MAE is an exploratory signal, not evidence of general superiority or cross-simulator transfer. This comparison also does not answer whether a model trained on V9 generalizes to V11 when V11 has been repeatedly inspected.

## Next experimental phase

1. Freeze candidate hyperparameters, preprocessing and selection logic using V9 development data.
2. Add official/model-author forecasting baselines (e.g. TFT, Chronos, TimesFM) with compatible feature and covariate protocols; record model versions and comparable information sets.
3. Predefine a genuinely new, unseen SeQUeNCe test grid (V12), stratified by active vs. complete zero-throughput cases, and specify the primary metric *before* observing outcomes.
4. Evaluate on independently generated scenarios, report per-run MAE, active-bin MAE, failure-regime MAE and paired scenario-family bootstrap intervals.
5. Only after step 4, consider aligned QuISP tests as a separate simulator-transfer question.
