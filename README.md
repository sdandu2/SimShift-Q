> **Milestone 21:** See the [V21 reproducibility release candidate](v21/README.md) for the final report, independent confirmation, verified source and reproduction instructions. The Phase 1 README below is retained for historical context.

# SimShift-Q

**Forecast Reliability Under Signaling-Delay and Quantum-Memory Shifts**  
*PatchTST-derived time-series forecasting of end-to-end entanglement deliveries in SeQUeNCe*

SimShift-Q investigates whether a classical learned forecaster can predict end-to-end quantum-network entanglement delivery counts, and how its reliability changes when signaling latency or quantum-memory coherence differs from the conditions used during training. This is a **research prototype**, not a quantum processor model or a deployed network control system.

## Research task

- **Simulator:** SeQUeNCe 1.3.1; three-router linear network with intermediate BSM nodes.
- **Target:** newly completed end-to-end entangled pairs, in 5-ms bins.
- **History/horizon:** previous 16 bins (80 ms) → next five bins (25 ms).
- **Architecture:** compact PatchTST-derived, channel-fusion model; later versions include known request schedules, signaling delay and coherence time.
- **Protocol:** hold out **complete simulation runs**, not overlapping windows; report active-bin error and scenario-level uncertainty.

## Verified archived Phase 1 results

The frozen **V11** assessment used **20 paired scenario families × 3 delays × 5 coherence settings = 300 simulation runs**. Values below were independently recomputed from the included `run_scores.csv` during repository preparation; they are **not** the result of rerunning SeQUeNCe in a new environment.

| Method | Mean run MAE (pairs / 5-ms bin) | Active-bin MAE |
| --- | ---: | ---: |
| Two-stage PatchTST (configuration-only classifier) | **0.936** | 1.315 |
| Direct coherence-aware PatchTST | 0.956 | 1.340 |
| Schedule-gated moving average | 1.755 | 2.510 |
| Always-zero diagnostic | 3.424 | 4.797 |

**Important negative result:** the two-stage versus direct-model gain is only ~0.020 MAE, with a paired seed-bootstrap 95% interval of **[−0.013, 0.057]**. The direct model is more accurate on **complete zero-throughput** runs (MAE 0.057 versus 0.238), while the two-stage model is better on the 240 functioning runs (1.110 versus 1.180). No general superiority claim is made for the two-stage approach.

![Final V11 forecast comparison](results/figures/final_robustness_v11_20261030T164210Z/coherence_mae.png)

See the full source figures in `results/figures/final_robustness_v11_20261030T164210Z/` and the original manuscript [`SimShift-Q_Phase1_Research_Paper.docx`](SimShift-Q_Phase1_Research_Paper.docx).

## Quick start (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-ml.txt
python -m pip install -e .
python -m pytest -q tests
python scripts/verify_v11_results.py
```

The last command checks published **archived** metrics and SHA-256 hashes, without retraining. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the original Windows environment, full-data restoration, and notebook execution instructions.

## Project layout

| Folder | Contents |
| --- | --- |
| `src/simshift_q/` | SeQUeNCe runner, data processing, transformer implementations and evaluation |
| `notebooks/` | Original chronological experiments **01–15**, preserved with saved outputs |
| `configs/` | Original simulation, model and dataset scenario settings |
| `tests/` | Validation suite (91 tests passed in audit environment) |
| `results/checkpoints/` | Small trained models, logistic classifier and source checkpoints |
| `results/metrics/final_robustness_v11_*/` | Frozen V11 result CSVs, predictions and uncertainty summaries |
| `results/figures/` | Experiment figures, including final V11 visualizations |
| `results/logs/` | Experiment manifests and source metadata |
| `data/processed/dataset_v9_coherence_aware/` | Frozen V9 scaler and split manifests only |
| `examples/` | A pair of representative simulated V11 feature traces |
| `docs/` | Reproduction protocol, research notes, data dictionary and audit |

## Full research artifacts

The full collection of simulator runs, raw and processed data and older large metric outputs is distributed **separately** as `SimShift-Q_Research_Artifacts_v0.1.0.zip` to avoid committing thousands of generated files. When this repository is published, attach that companion archive to **GitHub Release v0.1.0**. Its download URL is deliberately not inserted until the archive has been uploaded.

To restore from the ZIP downloaded into this directory:

```powershell
Expand-Archive -Path .\SimShift-Q_Research_Artifacts_v0.1.0.zip -DestinationPath . -Force
```

## Scope and limitations

- This is **within-SeQUeNCe parameter-shift testing**, not SeQUeNCe-to-QuISP transfer.
- Only a three-router topology and five-step **count** forecast are implemented for the final comparison; the initial proposal's broader targets are not completed claims.
- More modern forecasting baselines and additional topologies are planned, **not included or beaten** in this release.
- Overlapping windows are correlated; V11 inference resamples whole seed-defined scenario families.
- `.pt` and `.joblib` checkpoints are serialized models; load only artifacts from trusted sources.

## Attribution and citation

This research uses the [SeQUeNCe quantum-network simulator](https://github.com/sequence-toolbox/SeQUeNCe) and a **PatchTST-derived** approach, not the pretrained weights or unmodified official PatchTST implementation. See [`references/README.md`](references/README.md) and the Phase 1 manuscript for references and implementation lineage. Reuse terms for the original SimShift-Q code and data still require an explicit author-selected license; see [`docs/LICENSE_DECISION.md`](docs/LICENSE_DECISION.md).
