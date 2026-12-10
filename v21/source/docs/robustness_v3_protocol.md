# SimShift-Q: Signaling-delay robustness V3 protocol

**Notebook:** `notebooks/07_delay_robustness.ipynb`  
**Configuration:** `configs/robustness_v3.yaml`

## Research question

Does varying classical signaling delay during training improve the transfer reliability of a PatchTST-derived channel-fusion forecaster? Does explicitly observing the known delay improve this further?

## Experimental controls

- **Reference-only training:** 36 independent scenario seeds at **0.1 ms** signaling delay.
- **Mixed-delay training:** those **same 36 scenario seeds**, with one simulation per seed assigned to **0.1, 0.2, or 0.4 ms** in a balanced rotation.
- Each training arm sees **the same number of simulation runs and windows**, and scenario settings are matched seed-for-seed across arms. Only the assigned signaling delays differ.
- **Validation:** eight independent seeds at **0.1 ms**; the same validation scenarios are used for all variants, for early stopping only.
- **Fresh test seeds:** ten new seeds with paired **0.1, 0.3, 0.5 ms** runs; all other scenario settings are matched within each seed. **0.3 ms** is interpolation relative to mixed training delays; **0.5 ms** is extrapolation.
- Model architecture is held fixed within the delay-input ablation except for the extra history channel carrying the known delay value. All models have the same optimization budget and random initialization seed.

## Models and baselines

A 2x2 ablation uses `FeatureFusionPatchTST` with future-known request schedule: training distribution (reference-only/mixed) × known-delay input (absent/present). This is **not the official unmodified PatchTST architecture**. Three baselines are also evaluated: moving average, persistence, and a train-only-fallback schedule-gated moving average.

## Guardrails

1. No test-run forecasts or outcomes are used during training, normalization, or checkpoint selection.
2. A distinct scaler is fitted to each arm's training runs only.
3. Full simulation runs are split as indivisible units; overlapping forecast windows do not count as independent replicates.
4. Forecast error is summarized first within independent complete runs, then across runs.
5. Signed bias is reported so overprediction does not get hidden by absolute error.
6. Negative-prediction clipping is a *predefined postprocessing ablation*, reported alongside the unclipped predictions, not applied using test-fitted thresholds.
7. **Prior V2 experiments already examined 0.3 and 0.5 ms shifts**. The exact *test seeds and scenarios* are fresh, but the delay settings themselves are not preregistered or wholly unseen during research design. Findings should be described as exploratory, not strict confirmatory proof.
8. Validation uses only the reference 0.1 ms regime; this fair common checkpoint-selection criterion may not select the strongest shift-robust mixed model. That trade-off must be documented.
9. The simulated single-reservation trace is not a general quantum-network traffic trace; assumptions and limitations should be retained.

## Expected outputs

A complete run writes `data/processed/dataset_v3` and fresh experiment folders under `results/metrics`, `results/figures`, `results/checkpoints`, and `results/logs`. The experiment JSON records software versions, hashes, configuration, and selected epochs.
