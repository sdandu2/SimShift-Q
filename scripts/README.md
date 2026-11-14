# Reproduction utilities

- `verify_v11_results.py`: independently summarizes the archived final V11 per-run scores and checks source SHA-256 hashes; does not retrain or rerun SeQUeNCe.
- `notebooks/15_final_robustness_evaluation.ipynb` (at repository root): original end-to-end final evaluation notebook; requires the accompanying research data archive and supported Python environment.

From repository root: `python scripts/verify_v11_results.py`.
