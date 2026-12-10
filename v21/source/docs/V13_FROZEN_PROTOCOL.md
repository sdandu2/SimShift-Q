# V13-D: development selection and pre-test artifact freeze

This code **does not run V13 simulations or score V13 forecasts**. It locks the existing V9 development candidates and training-only zero-delivery calibration before future held-out evaluation.

## Selection made from V9 development (2 validation families)

- Primary: `histgb_condition__attenuate_0p5`, with already-trained HistGB, V9-train risk model, OOF V9-train calibration, and zero-delivery probability multiplier `1 - 0.5 p_zero` on eligible active horizons.
- Unmodified `histgb_condition` is the predeclared within-model comparator. `histgb_condition__attenuate_1p0` is the risk-focused sensitivity analysis, not a post-test alternative primary.
- Also report `lightgbm_condition`, `ridge_condition`, `patchtst_condition`, `frozen_patchtst_v9`, and `schedule_gated_average`. The frozen V9 PatchTST sees fewer features than the new condition-aware candidates; comparisons are descriptive, not architecture-controlled.
- Eligibility: ≥2 known scheduled-active future steps; threshold 0.5 pairs for reporting false delivery predictions. Schedule gating and nonnegativity are mandatory.
- V9 validation overall MAE rounds to 0.6718 for both 0.5 and 1.0 attenuation. Functioning MAE is better at 0.5 (0.7975 vs 0.7998); zero-throughput MAE at 1.0 is better (0.0317 vs 0.0434). These are descriptive development results, not independent test evidence.

## Prospective confirmation plan

40 independent seed-defined scenario families × 12 matched conditions = 480 simulations. 20 families are parameter-shift and 20 families are joint-shift. The seed-defined family (not a correlated sliding window) is the independent bootstrap cluster. MAE in joint-shift runs is the primary model contrast. Additional reliability outcomes examine zero-throughput error, active false-delivery forecasts, eligibility-conditioned zero-horizon Brier, and functioning MAE. Two thousand paired family bootstrap replicates with seed 31.

**Caution:** Parameter and joint-shift conditions were selected based on V12 exploratory results. New V13 seeds supply confirmation under that previously selected grid, not an independently preregistered protocol.

## Controls

1. Verify the archived V9 audit, data/model hashes, the full V13 candidate checkpoint archive, and V13-C trained risk calibration archive.
2. Confirm no prospective V13 test traces exist before creating the freeze bundle. No data are generated in this step.
3. Copy the trained models and V9 normalizer into `results/benchmarks/v13_frozen/artifacts/`, hash the copies and originals, and store the predeclared protocol, 480-run plan digest, train-only moving-average cold-start constant, source digests, and package versions.
4. `verify` checks the saved digests and prospective plan; it does **not** test model correctness on V13. It may be rerun later even if V13 traces have been generated. The `freeze` operation fails if repeated or if V13 data already exist.
5. **Do not generate V13 runs yet.** The prospective generation/evaluation runner still needs to be implemented, reviewed, and locked separately; any code change to preprocessing/model evaluation must be versioned before generating test data.

Commands:

```powershell
python scripts\freeze_v13.py preflight
python scripts\freeze_v13.py freeze
python scripts\freeze_v13.py verify
```
