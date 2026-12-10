# Notebook 10 — Memory-coherence shift protocol

- **Purpose:** Evaluate whether the exact model and policy frozen in Notebook 09 remain reliable when memory coherence time varies within SeQUeNCe v1.3.1.
- **No retraining or retuning:** The Notebook 09 selection lock, corresponding V4 checkpoint, original V4 scaler, historical features, future-schedule features, and original training-calibrated baseline fallback are reused unchanged.
- **Simulator mechanics:** Change both `coherence_time` (seconds) and its derived `decoherence_rate` (inverse seconds) consistently. Record actual memory-expiration callbacks, not only overall delivery counts. These short coherence times are exploratory, not hardware-calibrated.
- **Pilot:** Three separate scenario seeds (9800–9802), delay fixed at 0.3 ms; test 10, 0.1, 0.01, and 0.001 seconds for sensitivity. Pilot outcomes do not select model, inference policy, test settings, or checkpoint.
- **Evaluation:** Twelve fresh scenario seeds (10000–10011), each at delays 0.1, 0.3, and 0.5 ms and predeclared coherence times 10, 0.01, and 0.001 s. All other parameters are paired within each seed. Complete simulator runs are the unit of inference.
- **Metrics:** Run-level MAE, RMSE, signed error, pair counts, expiration events, negative-prediction fraction, paired baseline-minus-model MAE, run win rate, and clustered 95% bootstrap intervals.
- **Inference:** Only known delay, request schedule, and observed history are fed into the saved model. Coherence time is an unobserved shift variable; the model receives no explicit coherence feature.
- **Limitations:** This is a parameter-shift study *inside SeQUeNCe*, not transfer to QuISP. A low-output regime can have a deceptively low absolute MAE; report outputs and counts next to errors. The 0.3/0.5 ms delays were previously explored. All inference is conditional on this simulated scenario family.
- **Reproducibility:** Preserve the lock hash, checkpoint hash, raw trace metadata, model/scaler config, plan hash, results, and simulation version. Raw run files must not be overwritten.
