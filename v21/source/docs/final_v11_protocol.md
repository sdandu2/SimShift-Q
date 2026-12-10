# Notebook 15 — Final robustness evaluation

## Scope

An exploratory, frozen-model confirmation study within **SeQUeNCe**, not a transfer test between independent simulators. The main comparison is the Notebook 13 coherence-aware PatchTST versus the Notebook 14 configuration-only two-stage PatchTST. The schedule-gated moving average is a training-calibrated reference; always-zero is a diagnostic control.

## Sources and frozen settings

- Load the most recent saved Notebook 14 experiment by default (`source_experiment: null`) and the exact Notebook 13 checkpoint named by its metadata.
- Load Notebook 14's conditional PatchTST checkpoint and configuration-only logistic classifier. Do not retrain or recalibrate either model.
- Reuse Dataset V9's training-only target normalizer and the schedule-aware baseline fallback calibrated on V9 **training** runs.
- Preserve source SHA256 hashes, full configurations, run manifests, predictions, and per-run metrics.

## Evaluation design

- 20 new seeds, 19000–19019, each tested on a complete 3 × 5 paired grid: delays 0.1/0.3/0.5 ms; coherence 2/3/4/5 ms and 10 s.
- Randomized request timing, memory allocation, and link length are held constant within a scenario seed and vary across seeds.
- Each of the 300 simulations constitutes one independently generated run, but the **20 seed-defined scenario families** are the independent units for cross-condition statistical intervals.
- Each forecast uses 16 observed 5-ms bins and predicts the next five bins. Future inputs contain the **known request schedule**, not measured future outcomes.
- No tuning or selection is performed on these fresh scenarios. The delay/coherence choices have been explored in earlier experiments, so this is fresh-seed confirmation rather than entirely independent hypothesis generation.

## Metrics and interpretation

- Evaluate MAE, RMSE, signed bias, and active-bin MAE per complete run.
- Group results by delay, coherence, active/zero-throughput regime, and scheduled request phase.
- For each paired comparison compute baseline MAE minus candidate MAE; positive is better.
- Bootstrap **scenario seeds** (not windows or individual condition runs) for 95% percentile intervals, retaining the full paired condition grid in each resample.
- Examine zero-active-horizon classifier Brier scores and sensitivity/false-alarm rates on eligible future windows; runs with no positive or negative labels may have undefined class-specific rates.
- Validate no negative predicted counts and no deliveries outside scheduled request windows.

## Key limitations

- One three-router topology, one quantum-network simulator, one family of entanglement-delivery definitions; not cross-simulator validation.
- Simulated events within a scenario may be temporally correlated. The bootstrap is conditional on the simulation design and seed-generating process.
- Configurations with no observed deliveries can make relative-percentage errors undefined. Absolute count errors remain interpretable.
- The 10-second condition is a long-memory reference; the shorter conditions are concentrated around observed transition regions.
