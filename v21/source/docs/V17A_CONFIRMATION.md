# V17-A — prospective independent confirmation dataset

Reference: V16-F lock `13a787c269edcf3dd03eb46b2d960cb55d75b81376ad41785fdfd33aef07144f`. No changes to prior source, data or references. Verify the actual live simulation and feature-building sources against the frozen snapshot. Seal the full plan before smoke; verify the separately sealed smoke dataset before full generation. Resume at complete-family boundaries. Never discard or replace rejected, sparse or zero-delivery runs. On a technical failure stop and preserve the plan; any material protocol amendment must be disclosed and sealed before evaluation.

## Fixed design

104 graph/configuration families, 44 distinct physical settings, three independent base seeds per family, four matched intervention cases (sham, +3, +8, +20 dB per optical arm on the final selected-route edge). 1,248 simulations, 37,440 potential windows (origins 16–45 inclusive, 16 observed bins, 5 forecast bins). Each physical setting in the primary cohort appears in all four topology types, using separate seeds. The primary statistical unit is the physical setting, not the individual run, seed, or window. The three neural training seeds are fixed; average their individual losses, not their predictions. Primary group count 20, not 80. The finite topology mix is fixed and equally weighted, not a sample from a population of arbitrary graphs. Sample size is a prospective feasibility/budget choice, not a powered calculation.

| Cohort | Families | Settings | Runs |
|---|---:|---:|---:|
| confirmation_topology_shift | 80 | 20 | 960 |
| confirmation_in_range | 12 | 12 | 144 |
| confirmation_physical_shift | 12 | 12 | 144 |

Primary types: chain5 (4 hops), ring5 (2 hops), branch5 (3 hops, edges 1–2, 2–3, 2–5, 3–4; source 1, destination 4), chorded_ring5 (2 hops, edges 1–2, 1–5, 2–3, 2–4, 3–4, 4–5; source 1, destination 4). Chain5 and ring5 were examined in development but not trained on. Branch5 and chorded_ring5 are new graph types relative to V16. Report each type and the pre-specified two-type subgroups separately as secondary analyses. All four are five-router graphs, within the frozen five-slot loader; no claim of generalization beyond five routers. Static routing, single service, uniform arms, all-to-all classical delay, no concurrent workload or rerouting.

Primary physical settings sampled without replacement from lengths 0.6/0.85/0.95 km, delays 0.06/0.12/0.14 ms, coherence 15/30/60/70 ms (five settings per coherence), memories 4/6/8. In-range settings sampled from remaining pool, four distinct settings per seen topology (chain3, chain4, diamond4). Physical shift draws from lengths 1.65/1.85/2.2 km, delays 0.26/0.32 ms, coherence 8/25/65 ms, memories 4/6/8. Joint tuple disjoint from all D2 configurations, including validation. Plan design seed 17031, simulation base seeds 200000+100*i+20*j. Four intervention cases share seed; start 85/105/125 ms, duration 30/40/50 ms. Fixed duration 250 ms, request 20–230 ms, 5-ms bin. Smoke: 7 families, 84 runs, 300000+100*i+20*j seeds, separate physical setting (0.65 km, 0.08 ms, 25 ms, 6 memories), no confirmation scoring. Smoke tests feasibility only; never tune using confirmation data.

## Frozen evaluation (V17-B, not part of this generator)

Use exact V16-F models and normalization, fixed 50:50 median/persistence anchor, rolling median fallback at historical mean <=1 pair/bin, and frozen risk thresholds. The primary endpoint is active-step MAE gain (persistence minus guarded adjacency-free) on the full primary cohort. Average errors within run, graph family, physical setting and across training seeds as frozen; 20,000 paired physical-setting bootstrap draws, seed 31, two-sided 95% interval. Success iff lower endpoint >0. No retraining, selection, recalibration or threshold changes. All frozen comparators and secondary endpoints in `lock.json` remain mandatory. Report unfavorable outcomes and subgroup trade-offs. No claim of real-world validation; only prospective simulator confirmation.

## Execution

`plan`, `smoke`, `generate`, `verify` in order. `generate --max-families N` is optional for bounded progress; rerun `generate` to resume. `data/v17_confirmation` and `data/v17_confirmation_smoke` separate. The inventory report deliberately omits observed throughput metrics; per-family trace and diagnostic metrics are sealed on disk. Do not open these until frozen evaluation. No fitting or inference in V17-A. Share plan and completion hashes, not raw data, before V17-B.
