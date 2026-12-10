# V13-C: Zero-Active-Delivery Reliability (Development Only)

This additive experiment **does not** create, train on, inspect, or evaluate V13 held-out simulations. It does not alter the V9/V11/V12 experimental files or the saved V13 candidate checkpoints.

1. Rebuild V9 train and validation 16-to-5 windows under the archived **train-only** scaler.
2. At each forecast origin, use only observed history (five channels), known request schedule (three future-known channels) and static network configuration (four known settings). The regressor's future target and whole-run throughput are **not** prediction inputs.
3. Among eligible horizons with at least two scheduled-active bins, label the horizon as a zero-delivery event only if every scheduled-active future bin has zero actual deliveries. Labels are training supervision, not input features.
4. Fit a regularized logistic predictor on V9 **training** windows. Every seed-defined family has equal total fitting weight. Use leave-one-family-out training-only predictions to fit a one-dimensional sigmoid recalibrator. This is not a leakage-free estimate of post-calibration Brier on training data.
5. Evaluate predicted failure probability on V9 **validation**. The warning threshold of 0.5 is pre-specified; this patch does not tune it on the validation outcomes.
6. For a **diagnostic, not a deployable recommendation**, multiply existing V13 development forecasts by `1 - strength × p_zero` for strengths 0.5 and 1.0, only for eligible horizons, and reapply known future request gating. Because the original regressor already predicts zero in some cases, attenuation can double-count zero risk. Report changes on functioning and zero-throughput runs separately.
7. Save a self-contained V9-only diagnostic ledger and immutable outputs to `results/benchmarks/v13_v9_reliability_dev`. Report uncertainty limits due to just two V9 validation scenario families. This is not a fresh V13 test.

**Freeze requirement:** No V13 prospective test run should be generated until the candidate(s), risk treatment, thresholds, preprocessing, and analysis protocol are fixed and hashed. New decisions motivated by V9 development must be documented before creating V13 test traces.

## Anti-leakage checks

- Verify the original full V13 development prediction CSV and all saved input source paths against their archived SHA256 hashes.
- Verify every (run ID, forecast origin, horizon) key and actual target from the regenerated V9 validation windows.
- Reject missing, duplicate, shuffled, non-finite or physically invalid predictions.
- Preserve the original V13 model and trace output files byte-for-byte.
- Do not treat overlapping forecast windows as independent evaluation replicates.
