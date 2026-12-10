# V14-C information-group ablations — development protocol

This stage exists because V14-B unexpectedly found the train-diversified PatchTST adaptation ahead of tree models on **shifted validation**, while gradient boosting won in-range. This is NOT a held-out result, and a single cohort aggregate cannot establish why the difference occurred.

## Fixed information interface

- Past: 16×5 normalized measured network-history features (deliveries, three router memory fractions, recent delivery average).
- Known at forecast origin: delay, log10 coherence, request memory allocation and quantum-link length; constant during each 16-bin history and repeated across future steps.
- Always present: five future bins × three known schedule fields (activity, time to start, time to end).
- Target: five future bins of delivery counts. No target/future observed network signal enters the inputs.
- Output: inverse scaled, clipped nonnegative and zeroed for known inactive time bins, identically for all variants.

`full` retains all inputs; `schedule_only` removes observed history and static configuration; `history_plus_schedule` removes static configuration; `configuration_plus_schedule` removes measured history; `no_delivery_history` removes observed delivered count and its 3-bin average; `no_router_memory_history` removes three past router-memory fractions; `no_coherence_configuration` removes only log10 coherence. The deterministic future schedule is always present. A removed, standardized channel is set to zero, its **V14 training mean**. Every ablation is **retrained from scratch** with the same hyperparameters and family-disjoint datasets, never evaluated by masking an already trained full model.

HistGB and LightGBM are trained for all seven variants. The compact channel-fusion PatchTST adaptation is trained for the four main groups (full, schedule only, history+schedule, configuration+schedule), with the same architecture and hyperparameters as V14-B. The four neural variants have identical shapes, including constant masked channels; therefore this is an *information* comparison rather than a compute- or capacity-controlled head-to-head. No hyperparameter grid search in this stage.

## Split and scoring safeguards

V14 protected dataset, metadata plan and trace checks must pass first. The 48 training families provide weights/normalizer. V14 in-range validation (8 families) selects PatchTST checkpoints using normalized MSE. Shifted validation (8 families) is inspected only afterward as a **development diagnostic**. Trees use the original fixed V14-B settings, no validation-set tuning. All models are evaluated on the same run/window IDs and same output schedule gates.

Outputs contain by-cohort whole-run MAE, scheduled-active MAE, functioning-run MAE, zero-run MAE, five-step horizon MAE, per-run scores, full prediction ledger, neural learning curves, and **paired scenario-family bootstrap** intervals (2,000 draws, seed 31). Positive `(masked MAE − full MAE)` means removing that information hurt model accuracy; positive `(HistGB MAE − PatchTST MAE)` means PatchTST performed better. In-range and shifted cohorts differ in operating conditions and failure rates, so do NOT attribute cohort-level error changes only to generalization.

## Interpretation limits

1. Inputs are correlated, and dropping features can change optimizer/regressor behavior; differences are **associations conditional on this retraining procedure**, not causal contributions.
2. Future schedule is always available and output-gated; `schedule_only` is **not** a no-information forecast.
3. Family count is eight per validation cohort; overlapping forecast windows are not independent, and unadjusted bootstrap intervals are exploratory.
4. This is a compact channel-fusion PatchTST **adaptation**, not the original official PatchTST architecture.
5. The V14-B full-reference model is retrained from scratch here. Small numerical differences may result from PyTorch/GPU determinism; avoid claiming bit-for-bit replication of archived V14-B results.
6. No V11/V12/V13 test outcomes are loaded; neither V14 validation cohort is a future independent test. Protect all frozen V13 and V14 trace/manifest evidence.

## Running

Install patch, then `python scripts/run_v14_ablations.py audit`, `smoke`, and `train`. Full training saves once to `results/benchmarks/v14_feature_ablations`; smoke saves separately to `_smoke`. Repeated runs refuse overwrite.
