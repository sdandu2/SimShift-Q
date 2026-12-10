# Coherence-aware PatchTST (Dataset V9)

- Compare the same feature-fusion PatchTST architecture with and without explicit log10 memory coherence time; retain known future request schedules in both variants.
- Coherence time and signaling delay are configured before prediction; future delivery outcomes and expiration callbacks are **not** input features.
- Train on 0.1, 0.2, 0.4 ms signaling and 1, 3, 10, 10,000 ms coherence, with complete-run train/validation splits and training-only scaling.
- Evaluate new scenario seeds at 0.1, 0.3, 0.5 ms signaling and 1, 2, 4, 7, 10, 10,000 ms coherence. Unseen 2, 4, 7 ms and 0.3, 0.5 ms are parameter interpolation/extrapolation conditions, not cross-simulator validation.
- Compare with schedule-gated moving average; train-only nearest-condition rate baseline; and the unchanged Notebook 09 transformer, optionally with the previously studied three-bin history gate.
- Select checkpoints on validation normalized MSE only. Do not fit any calibration on test data.
- Report MAE/bias per independent simulation run, cohort-wise zero-throughput error, and paired scenario bootstrap intervals. Scenarios paired across conditions are **not** independent observations for aggregate across-condition uncertainty.
- Training and test run IDs and all configurations are stored in the manifest; no new selection-lock artifact is generated.
- The memory/expiration model is specific to SeQUeNCe and does not demonstrate cross-simulator or physical-hardware transfer.
