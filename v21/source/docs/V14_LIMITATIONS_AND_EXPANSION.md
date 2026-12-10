# SimShift-Q V14 — limitations, evidence, and enhancement decisions

**Scope:** Post-V13 design audit. This is a proposed V14 development-data plan, not a new independent test, not a frozen protocol, and not a simulator run. V11/V12/V13 frozen outputs must remain unchanged. Use existing V13 findings as historical motivation, never as additional V14 training examples or future V14 test evidence.

## What the current study genuinely establishes

- V13's prospectively selected HistGB with half risk attenuation improves joint-shift MAE relative to unadjusted HistGB and the frozen V9 PatchTST reference: paired gains +0.0186 and +0.3874 respectively (from saved single V13 frozen confirmation).
- Full risk attenuation, a *predeclared secondary method*, was better on total MAE. Its direct family-paired full-vs-half interval was calculated after examining V13 and remains exploratory.
- Conclusions concern a SeQUeNCe v1.3.1, three-router, single-request benchmark with 250-ms simulations and 5-ms binning. External hardware/other topologies are not tested.

## Limitations and actionable repairs

| Priority | Specific source-backed limitation | V14 response |
|---|---|---|
| P0 | V9 TRAIN comprises four scenario seeds, 48 runs and 1,440 highly overlapping windows. VALIDATION comprises two seeds, 24 runs and 720 windows. | Expand *independent scenario families* before increasing model capacity. Use grouped validation/bootstrap; window counts are not sample sizes. |
| P0 | V9 training links are only 1.0 and 1.5 km, whereas both V9 validation families use 2.0 km. Some configuration settings are static at the family level. | Broaden and stratify request and link configurations across new training families; audit per-family coverage and confounding. |
| P0 | Frozen V9 PatchTST has fewer known configuration inputs than V13 condition-aware models. The V13 PatchTST is a **custom feature-fusion adaptation**, not official pretrained PatchTST. | Equalize observed-history, future-known schedule and static-condition information; equalize training data, normalization, tuning/selection budget before architecture claims. |
| P1 | Lookback is 16×5 ms=80 ms; horizon 5×5 ms=25 ms; each trace lasts 250 ms. Forecast windows stride one bin, strongly overlapping. | Try 16/32/48 history bins, larger horizon choices, and assess feasibility relative to run length; compare results at fixed common horizons. Reserve longer-running traces for a separate controlled study. |
| P1 | 25.25% of V13 forecasted positions are schedule-inactive (18,180/72,000 per model), where correct zero predictions are imposed by design. | Promote schedule-active, functioning, and zero-throughput metrics alongside overall MAE. Do not equate deterministic inactivity with forecasting skill. |
| P1 | Complete zero-throughput occurs in 80/480 V13 runs, all among the 2-ms coherence condition (40 at 0.375-ms and 40 at 0.625-ms signaling delay). The risk classifier instead labels *zero deliveries over an eligible active forecast horizon*, a related but different target. | Report both targets separately. Add family-clustered Brier, recall, false alarms and calibration by physical regime; use horizon-specific operating loss. |
| P1 | Risk attenuation `prediction × (1 − strength × p_zero)` is a heuristic; the regressor may already encode zero risk. | V14-B/C: compare gate, mixture-of-experts and count-distribution/hurdle models; guard against double counting. |
| P1 | No real-world transfer, topology shifts, queuing of multiple overlapping requests, or simulator-to-simulator transfer. | Later V16 multi-traffic/topology experiments; measure definitions and event-hook parity before cross-simulator work. |
| P2 | Train/validation decisions and V12 insights influenced V13 design; V13 is prospective only within a preselected simulator grid. | Future test cohort must be newly designed and sealed before evaluating new methods. |
| P2 | 10-second coherence control is much longer than a 250-ms simulated run, and the 1-ms training coherence lies below one 5-ms measurement bin. | Track unit consistency, saturation/control interpretation and potential time-binning aliasing; consider multi-resolution traces. |

## V14-A proposed independent development data (not yet approved for generation)

**Draft configuration**: `configs/v14_training_expansion_draft.yaml`. A reproducible `plan_digest` includes the simulator parameters and seed-defined family pairing. The plan is separated from V13 models, simulator code, and evaluation runner.

- **Train:** 48 families × 12 paired delay/coherence conditions = **576 runs** (seeds 29000–29047).
- **In-range validation:** 8 families × 12 conditions = **96 runs** (seeds 30000–30007).
- **Shifted validation:** 8 families × 12 conditions = **96 runs** (seeds 30100–30107).
- **Total: 64 families, 768 planned development runs**, 23,040 overlapping 16→5 windows if each 250-ms trace yields the original 30 windows. No V14 test families have been selected.
- Expanded known conditions include request-memory allocations 2–8 and quantum-link lengths 0.75–3.25 km. The training set covers all 42 link-length × memory-allocation combinations; each link length appears in exactly eight training families. Scheduled request timing is balanced over valid start/end combinations *once per family*; all 12 delay/coherence runs within a family share that request and link scenario.
- Train/in-range validation grid: delays 0.1/0.3/0.55 ms; coherence 1/3/8 ms plus a 10-s no-decoherence-on-this-horizon control. Shifted validation: 0.15/0.35/0.65 ms; coherence 2/5/10 ms plus the same long-control. These values are provisional and may be revised **before** freeze/generation only.

### V14 B/C experiment controls

1. V14-A design review followed by **new source and data-generation lock**; no training on V12/V13 test traces.
2. Train-only scaler fitted on V14 train; do not edit the V9/V13 scalers or checkpoints.
3. Compare identical information budgets: observed network history, static condition fields, future-known schedule. The legacy V9 PatchTST is a historical reference, not an architecture-controlled baseline.
4. Grouped epoch selection/validation and paired scenario-family statistics. Evaluate both in-range and shifted validation independently; both are development sets, not held-out manuscript confirmation.
5. Run explicit **configuration-only**, **observed-history-only**, **schedule-only** and **full-information** ablations for both the forecaster and failure-risk component. This tests whether the risk predictor mainly exploits the known 2-ms coherence failure region or detects meaningful history-dependent precursors.
6. Evaluate active-only and functioning errors, zero-run false-delivery behavior and calibrated zero-active-horizon probability; include zero schedule and cold-start baselines.
7. Predeclare one primary candidate and references, then freeze *a new* future test protocol with new seeds before any next independent evaluation.
8. Do not change V11/V12/V13 files or rerun frozen V13 evaluation. V14 is a separate experiment family.

## How to run the audit

```powershell
python -m pytest -q tests
python scripts\audit_v14.py
code .\results\benchmarks\v14_preflight\REPORT.md
```

Only the new `results/benchmarks/v14_preflight/` directory is written. This audit never calls SeQUeNCe and does not score a model.
