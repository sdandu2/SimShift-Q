# Notebook 12 — causal zero-warning validation protocol

## Frozen assets and scope

- Load the exact Notebook 09 selection lock, Notebook 08 training-only scaler and checkpoint.
- Preserve that model, its normalization and schedule-gate policy; do not retrain.
- The full-run zero-throughput label is **only** for retrospective evaluation; it is never passed to the detector.
- This is a SeQUeNCe parameter-shift study, not a cross-simulator or hardware validation.

## Split and selection discipline

- Notebook 11 is exploratory. Do not tune the warning threshold on Dataset V7.
- Construct new, disjoint paired cohorts: 8 validation seeds beginning 12000, 12 confirmation seeds beginning 13000.
- Each seed is evaluated at signaling delays 0.1/0.3/0.5 ms and coherence times 1/2/3/5/10 ms and 10 s, with identical schedule, memory allocation, and link length across paired conditions.
- Candidate policies are `none`, or 3/4/6 consecutive **observed** active zero-delivery bins.
- Select **one** policy by equal condition-weighted mean of complete-run validation MAE. `none` is allowed to win. No condition-specific thresholds.
- Save an immutable selection lock before the confirmation cohort is generated.
- Compare the selected postprocessor, frozen transformer, schedule-gated average, and always-zero control on untouched confirmation seeds.

## Causal detector and reporting

- At each forecast origin inspect only the last `k` **historical** bins. Each bin must be scheduled active and have zero observed deliveries.
- If an alert fires, zero forecasts only for future bins scheduled active. The original locked schedule mask remains in effect.
- A temporary zero streak can cause false alarms in functioning runs. Report these explicitly.
- Detection latency is measured from the scheduled first active bin to the first alert *forecast origin*. It is undefined for runs with no alarm.
- Report sensitivity and false-alarm rates with their denominators; undefined fractions are `NaN` when a class is absent.
- Score MAE and bias by complete run; compare the zero and nonzero throughput regimes separately. Resample whole scenario seeds for paired bootstrap intervals.
- Always-zero is a diagnostic, not a deployable baseline. Do not allow it to win simply because an evaluation cohort is dominated by failed runs.
- A positive result means robustness within the tested parameter family, not universal detection of network failure.
