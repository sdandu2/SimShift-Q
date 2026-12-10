# MSML612 Interim Report Checklist

Check items only when supported by actual evidence. A working pipeline and preliminary results suffice; full project results are not expected.

- [ ] **Title and team details (0.5):** Project title, all member names, course and section, report date.
- [ ] **Introduction and problem statement (0.5):** Why simulator timing differences matter to multi-step forecasting.
- [ ] **Objectives and scope (1):** Standard PatchTST, relevant baseline comparisons, initial scope and later shift tests.
- [ ] **Methodology (2):** SeQUeNCe scenario, data provenance, per-run train/validation/test splits, models, metrics, Python/PyTorch versions.
- [ ] **Progress with evidence (3):** Actual generated traces, data plots, baseline forecast numbers; PatchTST training/loss plots if complete.
- [ ] **Challenges and changes (1):** Real issues, workarounds, and departures from the proposal.
- [ ] **Remaining work and timeline (1):** Concrete next milestones with dates through final report.
- [ ] **Individual contributions (0.5):** Each member's accomplished tasks and upcoming assignments; verify names.
- [ ] **References (0.5):** Full citations for the simulator, original PatchTST paper/code, cross-validation paper, and actual dataset/code used.

## Required evidence before claiming progress

| Claim | Evidence to save |
|---|---|
| We generated simulation data | Script + version + parameters + seed + raw trace sample |
| We produced forecast-ready windows | Preprocessing script + schema + split manifest + leakage checks |
| Baselines ran | Per-horizon metrics CSV + plot on a held-out run |
| PatchTST trained | Training config + loss curve + checkpoint metadata + held-out prediction plot |
| Shift robustness tested | Exactly defined held-out conditions + comparable test metrics |

**Important:** Never report hypothetical metrics as completed measurements.
