# Notebook 08 — Physical constraints and reference-weighted training

## Question
Can an explicit count constraint and a pre-specified reference-emphasis in training reduce negative delivery predictions and improve reference-delay accuracy without losing robustness to changed signaling delays?

## Controlled design

- Single shared training pool: 36 independently seeded SeQUeNCe scenarios, one run per seed, assigned evenly to classical delays 0.1, 0.2, and 0.4 ms.
- Eight **distinct validation scenario seeds**, each simulated at all three training delays. Validation windows never share simulator seeds with training or testing. Checkpoints for **all** models use the **same** mean-squared-error validation objective weighted 2:1:1 across 0.1/0.2/0.4 ms windows, chosen before testing.
- Twelve **new test scenario seeds**, each paired across 0.1, 0.3, and 0.5 ms. Only signaling delay differs within a test scenario. The 0.3 and 0.5 ms settings are not included in training or validation.
- Four PatchTST-inspired *feature-fusion* variants: uniform train weight with linear count output, reference-emphasized train weight with linear count output, uniform train weight with Softplus count output, and reference-emphasized train weight with Softplus count output. Same features, model hyperparameters, model initialization seed, and number of training windows.
- Reference-emphasized training uses weights 2 for 0.1 ms windows, 1 for 0.2 and 0.4 ms windows. Uniform uses weight 1 for all windows. Both training setups use the **same** validation objective described above.
- Differentiable nonnegative count head applies Softplus to raw delivered-pair counts, then transforms the result back into target-standardized units for the training loss. This is distinct from test-time clipping.
- Three baseline methods share a single training-only calibration: persistence, a 4-bin moving average, and a schedule-gated moving average with the cold-start rate computed only once from the shared training runs. There are **no** separate baseline calibrations for model variants.
- Test-time clipping to zero, and clipping plus schedule-gating to zero outside known request intervals, are separately labeled predetermined postprocessing analyses (not checkpoint selection).

## Inference and reporting

- Primary outputs: per-run MAE, RMSE, signed bias, negative-prediction fraction, relative MAE, and skill compared with schedule-gated moving average.
- Summaries average **complete simulation runs** rather than overlapping windows as if independent. Bootstrap intervals resample runs independently within each condition and are descriptive rather than confirmatory.
- All hyperparameter and model-selection decisions take place **before** the test outcomes are inspected. The validation delivery plot appears before training; fresh test outcomes are evaluated only after the checkpoints have been chosen.
- These results assess controlled timing-parameter transfer within SeQUeNCe, **not** cross-simulator transfer to QuISP.
- Test delays 0.3 and 0.5 ms were investigated in earlier notebooks. Fresh test seeds reduce reuse of exact scenarios but do not make the experiment fully independent of prior exploratory design decisions. Treat the results as exploratory.

## Files

The notebook loads `configs/physical_v4.yaml`, saves input windows at `data/processed/dataset_v4/windows/`, and saves figures, model weights, evaluation CSVs, and logs under timestamped experiment IDs.

The new code is in `src/simshift_q/{data,models,evaluation}/physical_v4.py`. The existing SeQUeNCe runner, trace annotations, and PatchTST-inspired feature-fusion model are reused without changing their original implementations.
