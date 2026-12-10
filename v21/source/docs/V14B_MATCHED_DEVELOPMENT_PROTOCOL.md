# V14-B: Expanded, matched-information development models

**Dataset:** the 768 traces generated and integrity-checked in V14-A2, comprising 576 training runs (48 scenario families), 96 in-range validation runs (8 families), and 96 shifted validation runs (8 families). No V11/V12/V13 test traces or predictions are loaded. Verify the V14 trace ledger and model-source lock before training.

**Forecast target:** `new_delivered_pairs`, 5-ms bins. Inputs are 16 measured-history bins and forecasts cover the next five bins. Windows never cross run boundaries, and targets strictly follow the forecast origin. Overlapping windows are not treated as independent performance replicates.

**Feature interface:** five past-only observed channels (`new_delivered_pairs`, three per-router nonraw fractions, and 3-bin rolling deliveries), four known configuration values (classical delay, log10 coherence in milliseconds, request-memory allocation, link length), and three known planned future schedule coordinates (active, time to start, time to end). All methods use equivalent information, with flattening for classical methods and sequence encoding for the transformer. The last four are known at forecasting time, not inferred from the target. Postprocessing enforces nonnegativity and zero outside the planned active window for *all* models.

**Normalization:** fit channel and target scalers only on complete TRAIN runs; no validation, V12 or V13 examples enter fitting. Train/validation scenario-family seed sets are disjoint. A strict audit checks raw known-static columns against each manifest.

**Model training:** fixed V13 development hyperparameters (Ridge, per-horizon HistGB, per-horizon LightGBM, feature-fusion PatchTST adaptation), starting at seed 31. These constitute **matched-input** comparison, **not** a formally matched hyperparameter-search budget. PatchTST checkpoint chosen by lowest normalized MSE on *in-range validation* only, using early stopping; shifted validation provides diagnostics, not checkpoint selection. `smoke` is abbreviated solely to test the pipeline and should never be reported as a result.

**Statistics:** equal-weight run-level MAE, RMSE, active-bin MAE, bias, functioning-run MAE and zero-run MAE, with separate in-range/shifted validation summaries and per-horizon error. Exploratory paired family bootstrap intervals cluster the 12 conditions within each scenario family; overlapping future windows are never resampled independently. Since both cohorts are development, even unselected shifted validation should not be called an independent held-out confirmation.

**Artifact integrity:** only writes to `results/benchmarks/v14_matched_development[_smoke]/`. No freeze source, V13 model files, V13 runner, or protected V14 trace files are changed. Refuses to overwrite existing results; include SHA256 provenance of the V14 ledger, generator lock, V14-B source/config.

**Next:** V14-C component ablations (history-only, configuration-only, schedule-only/full), followed by an independently frozen evaluation after model selection. Do not use archived V13 outcomes to select V14 training choices.
