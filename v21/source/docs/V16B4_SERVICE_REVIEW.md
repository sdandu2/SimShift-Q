# V16-B4 — archived service diagnostics (development only)

Run `python scripts/review_v16_joint_service.py evaluate`, then `verify`. No training, simulator execution or new dependencies. This is an additive experiment; never replace B3 or earlier reference archives. The runner verifies the B3 output hashes and upstream provenance, reconstructs the original inputs and target grid, aligns all archived point forecasts to it, and checks aggregate consistency. The original B3 predictions are unchanged.

## Protocol-aware gate

All B2 competing requests have a minimum 20 ms submission-to-start interval, checked against the sealed plan. B3's observed submission feature is schedule channel 3 (zero before the event, including an origin exactly at submission). If no submission has been observed, no competing service can occur in the first four 5 ms bins. The fifth bin remains possible. Preserve the original feasible mask (including observed rejection and approved schedule). No case, domain, future submission timestamp, actual admission or target is used to choose the gate. Actual counts are checked *after* the gate is computed; fail if any blocked count is positive. This gate is valid for the specific lead-time assumption, not arbitrary networks with immediate or unobserved requests.

## Fixed candidates

- `joint_lead_gate`: archived joint transformer, competing forecast gated.
- `tree_lead_gate`: archived joint HistGB, competing forecast gated.
- `a4_plus_joint_gate`: archived A4 primary-only forecast + gated joint transformer competing forecast.
- `rolling16_plus_joint_gate`: archived B3 rolling-16 primary forecast + gated joint transformer competing forecast.

All candidates use identical policies in optical and workload domains; there is no oracle domain selection. Total is the sum of the two forecasts. Original models remain comparators. We use equal run then family weights and 20,000 family bootstrap draws (seed 31); intervals are exploratory and unadjusted on reused development families. Admitted and known competing steps are separately reported, as are inactive competing steps. Risk models are unchanged. B3's rolling-16 baseline is preserved exactly (not substituted with A3's differently computed rolling quantile).

Outputs: `point_summary.csv`, `paired.csv`, `gate_audit.csv`, `derived_predictions.csv`, `REPORT.md`, `provenance.json`. Outputs are staged atomically and never overwritten. `verify` checks the output inventory and all hashes plus current upstream provenance. No simultaneous optical/workload intervention, no independent testing, no new performance claims until local evaluation. B4 was tested on synthetic fixtures; real B3 and V16 archives must be verified on the user's machine.
