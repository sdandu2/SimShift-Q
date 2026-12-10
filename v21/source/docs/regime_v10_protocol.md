# Regime-aware forecasting experiment (V10)

## Research question

Can a model predict zero deliveries over the **scheduled-active** part of the next five bins and use that probability to improve delivery-count forecasts? Does a simple configuration-only classifier provide as much predictive value as one that also sees historical delivery counts?

## Inputs and causal rules

- Training and validation: the saved V9 train/validation runs and V9 training-only scaler.
- Labels: **all zero delivered pairs over active future bins**; at least two future bins must be scheduled active. Entirely inactive horizons are *excluded* from classification.
- Configuration-only features: signaling delay, log memory coherence, request memory and link length, and known request schedule at the forecast origin.
- Configuration+history additionally uses observed delivery statistics and historical scheduled activity, never future observed outcomes.
- Two-stage forecast is (1 - probability of zero-active-horizon deliveries) × conditional forecast trained on **positive-active-horizon training windows**, multiplied by the known future active-request indicator.
- Simple two-stage comparator uses the same failure classifier with a training-only conditional nearest-neighbor delivery-rate estimator.
- Conditional PatchTST is a PatchTST-derived channel-fusion adaptation, not the original official channel-independent implementation.

## Experiment protocol

- Prior coherence-aware V9 model checkpoint remains unchanged.
- Two classifiers trained on V9 training runs. Their Brier scores are compared on V9 validation runs only.
- Conditional PatchTST checkpoint selected using the V9 validation set's positive-active-horizon windows.
- New V10 test runs use paired seeds 17000–17007 across three signaling delays and seven coherence conditions. These seeds do not overlap the V9 training, validation, or previous V9 test runs.
- Report full-horizon and active-bin MAE separately, plus run-level signed bias and regime-conditional scores.
- Classification: Brier score, sensitivity, and false alarms on eligible windows. These windows overlap; **complete simulation runs**, not windows, are the unit of replication.
- Paired MAE intervals bootstrap independent scenario seeds, keeping their matched condition grid together.

## Limits

- V10 delay/coherence conditions were informed by earlier experiments. Fresh seeds are independent realizations, not a completely untouched choice of test conditions.
- SeQUeNCe parameter variation does not establish transfer to QuISP or real quantum hardware.
- If a run has no observed pairs, the always-zero control is trivially perfect; comparisons must also consider functioning runs and false alarms.
