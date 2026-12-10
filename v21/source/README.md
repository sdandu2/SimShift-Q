# SimShift-Q

**Transformer Time-Series Forecasting Under Quantum-Network Simulator Shift**

Research project for MSML612. We will use SeQUeNCe to generate time-binned quantum-network traces, then evaluate a standard PatchTST forecasting model and simple forecasting baselines. Later experiments will test robustness to changed timing, quantum-memory, and other network conditions. Cross-simulator QuISP transfer is a *stretch goal*, not an initial requirement.

## Status

**Repository scaffold only — no simulation data, models, or experimental results have been generated yet.**

## Directory map

- `configs/` — documented pilot experiment settings (subject to revision).
- `data/raw/` — immutable simulator output; don't manually change these files.
- `data/processed/` — cleaned, time-binned time-series and run-level splits.
- `docs/` — research log, data dictionary, methodology, interim-report checklist.
- `notebooks/` — notebooks will be added after the folder structure is approved.
- `src/simshift_q/simulation/` — SeQUeNCe scenario configuration and event logging.
- `src/simshift_q/data/` — preprocessing, windows, and leakage-safe run splits.
- `src/simshift_q/models/` — PatchTST and baseline forecasting implementations.
- `src/simshift_q/evaluation/` — forecast and calibration metrics, plots.
- `results/figures/`, `results/metrics/`, `results/logs/` — saved experiment outputs.
- `scripts/` — repeatable experiment entry points.
- `tests/` — validation tests and consistency checks.
- `references/` — citation and source tracking.

## Research practice

1. Save each experiment's seed, simulator version, parameters, dataset run IDs, code revision, and timestamp.
2. Split by **complete simulation runs** before constructing overlapping forecast windows. Hold out parameter ranges/topologies for shift tests.
3. Do not use future event outcomes as input features. Separate observable features from targets.
4. Never claim a result in the interim report unless its raw traces, code, and plot/metric output are available.
5. Start small: a reproducible three-node SeQUeNCe pilot, basic plots, simple baselines, then PatchTST.

## Getting started on Windows (VS Code terminal, PowerShell)

```powershell
cd C:\Users\sammy\SimShift-Q
py --list
```

We will choose and create the compatible Python environment when implementing the first simulator notebook; don't install a simulator package solely from its name without verifying its official setup instructions. When ready, the intended workflow is a project-local `.venv`, `pip install -r requirements.txt`, and `pip install -e .`.

## Planned progression

**Milestone 1:** Set up environment and reproduce SeQUeNCe three-node scenario.

**Milestone 2:** Export validated time-binned traces and compare persistence/moving-average baselines.

**Milestone 3:** Train initial PatchTST and record loss/forecast plots for interim evidence.

**Later:** Held-out shift evaluation, optional condition-aware PatchTST, optional matched QuISP transfer.

See `docs/interim_report_checklist.md` and `docs/research_log.md` before starting experiments.
