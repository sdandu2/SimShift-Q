# V18 final validation and V19 data contract

## Captured environment

`research/v18/environment-capture.json` records the 136 package names and versions supplied by the original Windows environment, with the local editable path removed. `requirements-windows-py312.txt` pins all third-party packages except pip and setuptools (the runner bootstraps these separately). This is a version snapshot, not a hash-locked wheel archive. The original torch wheel index, CUDA build, platform-specific wheels and package availability are not proven by `pip list`. No dependency changes are made to the original environment. Python 3.12.10 is the reference; the runner allows any 3.12 patch on Windows and CI requests 3.12.10. A separately validated Linux dependency specification remains future work.

## Clean source validation

Run `python -B scripts/run_v18_clean_validation.py` from the original environment. It copies selected source/config/docs/test files into a temporary directory, omits historical data/results, creates a fresh venv, installs pinned dependencies, installs the local package without dependency resolution or build isolation, runs `pip check`, prints torch backend information and runs the explicit source-only suite. The temporary copy is removed on exit. It does not train or evaluate the frozen candidate. If a dependency is unavailable or incompatible the runner stops, not silently substitutes versions. Optional `--torch-index` selects a known wheel index for torch; only use an appropriate trusted index. Exact wheel hashes, CUDA parity and CI execution remain unverified. The GitHub workflow is a draft installed locally; do not publish until V21.

## V19 data boundary

Run `python -B scripts/export_v18_research_data.py PATH_TO_V17B_ZIP --out results/benchmarks/v19_ui_data/frozen_v1.json`. This standard-library exporter invokes the existing pinned verifier, then publishes the primary result, selection, threshold metadata and five saved summary tables. Values retain original units and row granularity; nonfinite numeric cells become JSON null, and training_seed remains a string because it includes aggregate labels. No reranking, refitting, threshold tuning or additional statistical claims are performed. The file is deterministic, and a conflicting existing export is rejected. Serve this data as frozen research evidence, not live inference. Raw prediction examples, simulation endpoints, frontend and FastAPI integration belong to V19; none are implemented here. The export includes source digests and archive identifiers; it does not independently verify simulator inputs or checkpoints. For deployment, the generated JSON can be packaged separately after review; results are currently git-ignored.

## Release gates

- Full local 372-test suite and both frozen/offline verifiers remain the existing research gate.
- Fresh Windows source-only installation and 333 tests must pass before V18 sign-off.
- GitHub workflow execution, wheel-hash locking and any public deployment remain unvalidated/deferred.
