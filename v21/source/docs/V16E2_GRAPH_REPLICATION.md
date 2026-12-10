# V16-E2 — Matched-seed graph replication (development only)

## Protocol
- Pin the full E1 provenance from the reviewed upload and verify all E1/D2 upstream hashes. Reconstruct D2 windows from local verified traces. Replay E1 seed 31 point, median, quantile and risk forecasts with keys and truth checked; max tolerance 2e-4 count and 2e-5 probability.
- Retain original seed 31, train graph and adjacency-free models from scratch at seeds 43 and 73. Identical E1 architecture, data, loss, optimizer, batch size, clipping, early stopping and in-range MAE checkpoint selection. Smoke trains new seeds for two epochs and reuses full seed 31; never report it as the full experiment.
- Fixed point-only anchor: 0.5 * learned median + 0.5 * schedule-masked persistence. Proposed after E1, no fitted weight or topology switch; still exploratory. Quantile and risk forecasts unchanged. No further classical model fitting.
- Compare active-step MAE and signed bias, interval score/pinball/coverage/width, eligible-window Brier/log loss, and per-seed pooled risk AP/AUROC/sensitivity/FPR. Point comparators include persistence, rolling median and zero. E1 trees remain archived, not retrained or included in E2 ledgers.
- Observable history strata: mean of last 16 counts <=1, >1 to <=5, >5. Stratified results per topology; no retrospective fault labels as model inputs. Small strata are descriptive.
- Average losses within run, then graph family, then physical ID. Seed-specific and mean-over-seeds summaries; no pooling seeds as independent physical samples. 20,000 physical-ID bootstrap draws with fixed seed 31, unadjusted exploratory intervals, conditional on these fitted seeds. Mean-over-seeds is an average of metrics, not an ensemble. Report each seed, do not select by shifted scores.
- Preserve all old files. New full and smoke directories separate, atomic publication and checksum inventory; rerunning into existing output refuses. Store new checkpoints and learning curves and all three seeds' ledgers, including seed-31 replay. Allow several hundred MB of disk space for results.

## Run
`python scripts/run_v16_graph_replication.py audit`, then `smoke`, `train`, `verify`.

No new simulator runs, no new packages. Actual D2 traces and full E1 archive must be present. No held-out confirmation or guaranteed calibration. No inference-time graph modification, new residual network, learned gating, or topology-feature removal in this milestone.
