# V12 known-delay feature repair — after generating 360 traces

## Bug and scope

The V12 trace generator used `annotate_observed_trace` plus `add_coherence_feature`
without invoking the V9 `with_delay_feature` transform. Its derived CSVs
therefore omit `classical_delay_ms_known`, one of the 12 frozen V9 scaler input
columns. Forecast evaluation fails before generating predictions. The new
simulation data are unaffected.

## Safe repair

From the SimShift-Q repository root, with the existing venv activated:

```powershell
python scripts/repair_v12_delay_feature.py
python scripts/run_v12_ood.py audit
python -m pytest -q tests
python scripts/run_v12_ood.py evaluate
```

Do **not** repeat `generate` or `freeze`. Do not modify the source files listed
in the frozen `source_sha256` manifest. This standalone repair script is new
and *not* in that list, so the original freeze remains verifiable.

The repair compares the frozen V12 manifest to the original scenario plan and
validates every derived CSV. It **only** appends a constant, known configuration
input (`classical_delay_ms_known`) from the matching manifest entry; it never
reads future delivery values to determine the feature. The script checks all
existing values are retained exactly and writes each feature CSV atomically.
It logs before/after file hashes and frozen-bundle identifiers at
`data/processed/dataset_v12_ood/feature_repair_known_delay_provenance.json`.
If interrupted, it may be rerun safely.

## Reproducibility note

The generated source code contains a confirmed trace-export bug. For this
already-frozen V12 experiment, the corrective feature derivation is an explicitly
logged preprocessing repair, not a change to the test plan, model, or outcomes.
Include the repair script and provenance record with the final research archive.
For the *next* benchmark version, make the trace generator produce both known
covariates correctly from the beginning and freeze that revised code before
creating any new test traces.
