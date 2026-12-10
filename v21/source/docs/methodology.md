# Methodology decisions (living document)

## Study framing

Primary question: Can a transformer forecast multi-step quantum-network resources and completion time series, and how does forecast reliability change when simulation timing assumptions change relative to conventional forecasters?

## Initial study

- **Primary simulator:** SeQUeNCe. Start with a three-node repeater chain.
- **Observations:** Past time-binned requests, resource occupancy, heralding or attempt events, and known configuration values, *only when available at prediction time*.
- **Candidate targets:** Future queue length, occupied-memory fraction, new successful end-to-end pairs. Add completion probability after confirming trustworthy labels. Fidelity only when defined.
- **Deep-learning model:** Unmodified/standard PatchTST first; explicitly record any later architectural adaptation.
- **Baselines:** Persistence, moving average, lagged regression. A GRU is a subsequent comparison if time permits.
- **Metric plan:** MAE and RMSE by horizon for numeric outcomes; Brier score and reliability curves if probabilistic targets are constructed.
- **Splits:** Entire simulation runs are train, validation, or test units; don't randomly split overlapping windows from the same run.
- **Shift tests (later):** Hold out network parameter ranges and at least one topology. Report both in-distribution and shifted metrics.
- **Cross-simulator extension:** Only evaluate QuISP after matching protocols, errors, and event definitions; otherwise label as future work.

## Questions to resolve during first simulator pilot

1. Which actual SeQUeNCe event hooks expose valid time-stamped measurements?
2. What is a meaningful time-bin width, balancing sparsity and observability?
3. Which resources are observable without leaking future outcomes?
4. Can request completion be attributed reliably to a particular bin/horizon?
5. Which parameter ranges generate enough variation for forecasting?

## Experiment principles

Record failures and negative results as carefully as successes. Document every simplification relative to the proposal. Freeze split manifests and run IDs before tuning.
