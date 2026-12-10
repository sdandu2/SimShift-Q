# SimShift-Q

**Distribution-shift-aware forecasting for simulated quantum networks**

SimShift-Q evaluates short-horizon forecasting of delivered entangled pairs, risk events and forecast uncertainty in SeQUeNCe simulations. The independent confirmation uses a frozen adjacency-free guarded point predictor, a Graph Transformer risk model, and rolling prediction intervals.

## Independent confirmation

The V17-B evaluation archive contains 1,248 simulation runs across 104 graph families; the primary cohort contains 20 matched physical settings across four training-excluded topologies. The frozen point candidate reduces scheduled-active-step MAE from 2.312359 to 2.083625 (9.8918%). Absolute gain: 0.228734; two-sided paired physical-setting bootstrap 95% CI [0.143748, 0.308970]; 19/20 settings improved. The predetermined criterion (lower confidence bound greater than zero) was met. Three training seeds were evaluated separately; losses were averaged before bootstrapping (20,000 draws, seed 31).

Secondary comparisons are descriptive, unadjusted for multiple comparisons. Explicit adjacency is not uniformly beneficial for shifted point forecasting. Risk thresholds can exceed their original false-positive budgets, and learned quantile intervals can under-cover. These experiments concern simulated single-service, static-routing networks with uniform optical arms and at most five routers, not validation on a deployed quantum network.

## Reproduce the result

See [V18 reproducibility notes](../../docs/V18_REPRODUCIBILITY.md), the [V17-A protocol](../../docs/V17A_CONFIRMATION.md), and the [V17-B protocol](../../docs/V17B_FROZEN_EVALUATION.md). The archived V17-B result ZIP is required for offline statistical reproduction; the original sealed V16-F reference and V17-A data are additionally required for full input verification. Release artifact hosting is pending.

## Source map

- `src/simshift_q/`: simulation, preprocessing, models, benchmarks and evaluation.
- `scripts/`: versioned experiments, freeze and verification tools.
- `configs/`: experiment parameters.
- `tests/`: regression and scientific consistency tests.
- `research/v17c/`: post-confirmation statistical analysis.
- `docs/`: experimental protocols and research history.

This draft is staged separately until license, artifact distribution, dependency capture and clean-environment validation are resolved. It does not supersede the README included in the original frozen reference.
