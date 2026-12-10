# SimShift-Q V13: Phase A/B research protocol and training audit

## Why V13 is a new experiment
V12 was examined after its frozen run evaluation. Its outcomes informed the hypothesis that compound parameter shifts amplify mistakes in a frozen PatchTST. **V12 is development history now, not a fresh test for newly engineered models.** A future V13 evaluation will require a new freeze *before* generating outcomes. The evaluation has NOT been implemented or executed in this Phase A/B patch.

## Feature-parity correction
The V9 scaler includes `request_memory_size_known` and `quantum_link_length_km_known`, but the v0.2 / V12 forecasting candidate history whitelist excluded them. The new V13 candidate training interface exposes **the same available information** to each new candidate:

- **Past observed, 16 bins**: `new_delivered_pairs`, three nonraw memory fractions (`r1`, `r2`, `r3`), and `recent_deliveries_mean_3`.
- **Known configuration at forecast origin**: signaling delay, log10 coherence in ms, request-memory size, and quantum-link length. Each value is verified constant across each historical window and compared with the run manifest.
- **Future-known, 5 steps**: schedule activity plus `ms_until_request_start` and `ms_until_request_end`, from the existing `make_future_schedule` implementation. No realized future delivery counts, occupancy states or test labels are included.
- Tabular candidate shape: `N x 99` (16 × 5 + 5 × 3 + 4).
- Condition-aware PatchTST input shape: measured history `N x 16 x 5`, separate future/known branch `N x 5 x 7` (schedule plus four repeated configuration values). Both are PatchTST-*derived* adaptations, not an official pretrained PatchTST.

All candidate models use the same V9 48 TRAIN runs (four seed-defined families). V9 24 VALIDATION runs (two families) choose the best PatchTST epoch and provide *development-only* model comparisons. Validation reuse is inherently adaptive and insufficient to claim generalization. V9 TEST, V11, V12 test results, and prospective V13 test outcomes never fit candidates or a scaler.

## Candidate lineup
New condition-aware Ridge (alpha 10), HistGB (five direct regression heads; 120 iterations), LightGBM (five heads; 150 estimators), and a new channel-fusion PatchTST with a separate known-configuration branch (45 maximum epochs, early stopping). All counts are inverse-normalized, nonnegative and zero-gated outside known scheduled-active bins. Existing frozen V9 PatchTST and schedule-gated moving average are *descriptive reference models*; V9 PatchTST does not receive the extra request-size and link-length inputs, so a performance difference is **not** an architecture-only ablation.

V13 Phase C will consider failure-risk calibration **using only development training/validation data**; classifier thresholds must be fixed before fresh V13 test outcomes exist. The exploratory `predicted > 0.5` zero-throughput warning here is descriptive, not a new failure classifier.

## Draft fresh-test design (not yet frozen)
- `parameter_shift`: 20 seeds 27000–27019; `joint_shift`: 20 seeds 28000–28019.
- Each family: 3 signaling delays (0.175, 0.375, 0.625 ms) × 4 coherence settings (2, 5, 8 ms and 10-s long-memory control) = **12 runs**.
- **Total 480 planned runs and 40 families**; request timing, request size and link distance fixed across conditions within each family. Joint-shift choices include request-memory allocations of 2/7/8 and quantum link distances of 0.75/2.75/3.25 km.
- This still measures **within-SeQUeNCe parameter changes**, not cross-simulator or real hardware transfer. Because we chose conditions using V12 findings, the complete research program is not prospectively preregistered.
- Proposed primary metrics *to formally freeze in Phase D*: joint-shift equal-weight run MAE and zero-throughput active-bin false-delivery diagnostics, paired by whole scenario family. Additional: functioning and inactive-bin MAE, RMSE, bias, horizon MAE, operating-regime stratification. A proposed 2,000-resample family-level bootstrap should retain all 12 paired conditions per seed.
- V13 test seeds must be disjoint from V9/V11/V12 and any other historical run manifest. This patch validates the draft and records its plan SHA, but **does not create a test manifest with outcomes or call the simulator**.

## Reproducibility and status

1. `python scripts/run_v13.py audit`: loads V9 train/validation, verifies frozen V9 train-only scaler, run boundaries, static configuration versus manifest and hash inventory. Does not inspect outcome columns from older tests.
2. `python scripts/run_v13.py plan`: generates metadata-only draft (`planned_scenarios.csv`, `confirmation_plan.json`) without simulation.
3. `python scripts/run_v13.py smoke`: 2-epoch minimal candidate integration check. Scores are not meaningful performance estimates.
4. `python scripts/run_v13.py dev`: full V9 development training/evaluation and validation forecasts, models, learning curve and provenance with SHA256 manifest. Refuses overwrite.

No tests are run automatically against prospective V13 simulation outcomes. The final evaluation, fresh scenario generation and freeze commands are intentionally reserved for the next, independent V13 phase.
