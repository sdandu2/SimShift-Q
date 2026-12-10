# V18 test profiles

The complete historical suite remains the release gate when its trusted inputs and model artifacts are available. Run `python -B -m pytest tests -q` from the repository root with `PYTHONDONTWRITEBYTECODE=1`.

A source-only checkout may not include bulk historical datasets or serialized models. Run `python -B scripts/run_v18_source_tests.py` to use the explicit node-ID manifest at `research/v18/artifact_dependent_tests.json`. Exactly 39 tests were identified from the audited source-only run (20 failures and 19 setup errors reporting missing historical files); the other 333 passed. The manifest identifies the first reported missing input, not every prerequisite. It does not generate fixtures, catch test failures, or alter the full suite. Stale node IDs cause an error. New tests are included by default. Any selected failure remains a failure.

Neither profile requires re-running the V17-B confirmation or changing its source. The tests may exercise small development fixture training, distinct from refitting frozen models. Source-only success does not establish full artifact reproducibility or a clean installation. The full suite, frozen evaluator verification and offline release verifier remain separate gates.

## Environment capture (local, not a portable lock)

Capture the original interpreter version, package freeze and `pip check` before creating a new environment. Keep raw `pip freeze --all` private until reviewed for credentials, private indexes and direct/local package references. A package list from one Windows environment is not a portable hash-locked environment, especially for PyTorch CPU/CUDA and simulator dependencies. Select CI versions only after checking this capture and testing installation separately.
