# Notebook 11 — Memory-coherence sensitivity and zero-throughput diagnostics

## Scope

Exploratory SeQUeNCe-only memory-coherence sweep. This notebook does not retrain the previously selected Notebook 09 forecaster. It loads the Notebook 09 model-selection lock and verifies its checkpoint, V4 scaler, and manifest hashes.

## Predeclared sweep

- Eight independent scenario seeds, beginning at 11000, which are kept disjoint from prior training, confirmation, and memory-shift scenario seeds.
- Three signaling-delay settings: 0.1, 0.3, and 0.5 ms.
- Coherence settings: 1, 2, 3, 5, 7, 10 ms and 10 s control.
- Each seed keeps the same request start/end, memory request size, quantum link length, and other simulator settings across all 21 matched delay/coherence combinations.
- Total planned simulations: 8 × 3 × 7 = 168, each with a 250 ms simulated duration and 5 ms time bins.
- Pilot-informed coherence choices and prior inspected delay values mean this is an exploratory sensitivity analysis; the sweep is **not** an independent, preregistered confirmation of a new threshold.

## Metrics

- True total delivered end-to-end pairs and memory expiration callback count per run.
- Mean delivery rate, the fraction of complete simulations with zero deliveries, and between-run variation.
- Frozen transformer MAE and bias vs the schedule-gated moving average, run level first.
- Paired MAE differences with a 2000-draw percentile bootstrap of independent scenario seeds.
- An always-zero comparator to expose the zero-throughput regime's tendency to reward trivial forecasts.
- Rate-normalized MAE is **undefined** for runs with zero observed deliveries.

## Historical zero-warning (exploratory ablation)

The fixed warning algorithm triggers only after the last **four** observed, scheduled-active bins have all delivered zero end-to-end pairs. Historical activity and delivery counts are read from the normalized input window and returned to raw units using the **unchanged training scaler**. The warning never looks at future measured outcomes, simulated expiration events, coherence time, or the retrospective complete-run zero label. For an alerted origin, a diagnostic version of each forecast is set to zero on *scheduled-active future steps only*. The original locked model stays unchanged. This is an exploratory, rule-based comparison, not a validated quantum-network failure detector.

Score warning sensitivity among completely zero-throughput runs and run-level false-alarm rate among nonzero-throughput runs. These retrospective labels enter only evaluation; they must not enter the warning. A warning cannot trigger before four active historical observations exist. For cohorts with no zero-run or no nonzero-run examples, the corresponding rate is undefined.

## Reproducibility and boundaries

Outputs are separated under `data/processed/dataset_v7_coherence_sweep`, `results/metrics/memory_v7_<UTC>`, `results/figures/memory_v7_<UTC>`, `results/logs/memory_v7_<UTC>`. Immutable scenario-plan metadata are placed in `results/locks` before simulation. Raw SeQUeNCe runs are reused only when the saved configurations exactly match. No synthetic-smoke outputs count as scientific evidence.

The project cannot infer a sharp coherence-time threshold with these sparse values and eight seeds, nor can it establish cross-simulator transfer. Expiration callbacks are a simulator mechanism indicator, not a direct validated hardware decoherence measurement. There is only one request per run, so the detector does not cover overlapping traffic or multiple concurrent requests.
