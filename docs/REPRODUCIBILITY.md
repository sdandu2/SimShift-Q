# Reproducing SimShift-Q Phase 1

## Exact scope

The released research comprises a **three-router SeQUeNCe 1.3.1 simulation** and a PatchTST-derived forecasting family. The final Notebook 15 evaluation predicts five 5-ms bins using 16 historical 5-ms bins. It compares a direct coherence-aware model, a two-stage model, a schedule-gated moving average, and an always-zero control, on 20 seeds × 3 signaling delays × 5 coherence settings (300 runs). There is **no cross-simulator evaluation** in this release.

## Environment

- Original event metadata states Windows, Python **3.12.10**, SeQUeNCe **1.3.1**.
- The supplied local environment inventory includes **PyTorch 2.15.0** and is preserved in `docs/environment_inventory.txt`. This inventory is *not* a platform-independent lockfile.
- Python virtual environments should never be committed or copied between machines.

PowerShell from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-ml.txt
python -m pip install -e .
python -m pytest -q tests
python scripts/verify_v11_results.py
```

For hardware-specific PyTorch builds, use the official PyTorch installation selector in place of the generic wheel. If `py -3.12` is not available, install compatible Python 3.12 first.

## Data and the full Notebook 15 workflow

The **separate** `SimShift-Q_Research_Artifacts_v0.1.0.zip` contains generated `data/raw/`, processed datasets and extended historical metrics. It is intentionally not inside the GitHub repository ZIP. To restore it, download the release asset to the repository directory and run:

```powershell
Expand-Archive -Path .\SimShift-Q_Research_Artifacts_v0.1.0.zip -DestinationPath . -Force
```

This restores original paths under `data/` and `results/` without altering numbered notebooks. Review the archive before extraction; the files are simulated research outputs and the original notebook uses pickle-based checkpoints (`.pt`/`.joblib`), which should only be loaded from trusted sources.

Run the notebooks in numerical order when fully recreating the training history. For the frozen V11 evaluation, open `notebooks/15_final_robustness_evaluation.ipynb` after restoring the data, metadata and checkpoints. It may reuse cached runs or create new ones depending on local artifact availability. The original notebook selects the most recent regime-v10 metadata; avoid placing extra experiment metadata alongside the frozen release until after reproducing the reported result. Some generated experiment directories receive new timestamps when rerun.

## Reproduction levels

1. **Archived evidence check (verified):** `python scripts/verify_v11_results.py` recomputes means directly from the saved per-run CSV and validates model/scaler SHA-256 hashes. This is not a new simulator run.
2. **Unit tests (verified in release-preparation environment):** existing tests pass when the package is on `PYTHONPATH` or installed editable.
3. **Fresh SeQUeNCe + checkpoint inference (not verified in release-preparation environment):** requires `sequence==1.3.1` and a compatible complete ML environment. Execute locally.
4. **Train-from-scratch reproduction (not verified in release-preparation environment):** includes original notebooks 01–15 and independent simulation reruns. Not yet claimed to be a one-command workflow.

Do not interpret reported paired intervals as uncertainty across independent quantum-network platforms. Overlapping windows from one simulation run are correlated; the final study resamples whole paired scenario families.
