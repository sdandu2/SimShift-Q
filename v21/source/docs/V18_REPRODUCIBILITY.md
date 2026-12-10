# V18 — Reproducibility hardening (candidate)

No scientific model, dataset, threshold, evaluation parameter or archived result is changed by this patch. Existing V17-B provenance-bound source files must retain exact bytes.

## Incident history

1. The initial full V17-B collection rejected matching topology sets because a Boolean negation was missing. Corrected the live evaluator before full inference. The evaluator SHA256 changed from `e5aef732921042437bf56ba69e7c45e8aed47116cf7333aed6ed7f212b58ad74` to `d9a7f92da94e73dc762d656cb6a956f025fd06b04e07ea1814e117832419b223`. No scientific choices were changed.
2. Unrestricted pytest discovery imported duplicate tests from the V16-F snapshot and generated 34 unsealed bytecode cache files. Only these unexpected files were removed; no protected files were missing. The original reference lock and plan/completion hashes were subsequently verified.
3. The evaluator's `verify` CLI always selects the full archive: `smoke = args.stage == 'smoke'`. Smoke verification therefore requires its own explicit production API call. Do not change the provenance-bound evaluator simply to improve the CLI.
4. Corrected smoke and full evaluation were verified. The full archive is independently pinned by its provenance digest in `scripts/verify_v18_release.py`.

## Local checks (existing environment)

From the project root in PowerShell:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
python -B -m pytest tests -q
python -B scripts/run_v17_frozen_evaluation.py verify
python -B scripts/verify_v18_release.py "$HOME/Downloads/SimShift-Q_V17B_Results.zip"
```

For smoke-only verification: `python -B -c "import sys; sys.path.insert(0,'scripts'); import run_v17_frozen_evaluation as v; _,_,_,m=v.audit(v.ROOT,True); print(v.verify_archive(v.output(v.ROOT,True),m))"`.

For archive-level analysis into a new output directory: `python -B research/v17c/analyze_v17c.py PATH_TO_V17B_ZIP --out results/benchmarks/v18_reproduced_analysis`. This does not retrain models. Offline archive verification does not establish original simulator/checkpoint provenance; the full evaluator audit does so using local sealed artifacts.

## Capture environment before changing dependencies

The requirements files are not locks. The package advertises Python >=3.10, but `hashlib.file_digest` in the frozen verification path needs >=3.11. The confirmed Windows run uses Python 3.12 and the simulator pilot pins SeQUeNCe 1.3.1. Do not upgrade the original environment, install arbitrary simulator builds, or deserialize untrusted checkpoints/joblib objects. Capture Python version, `pip freeze --all`, `pip check` and simulator origin in a local ignored folder; review for credentials, local file paths and private package URLs before publication. A freeze is an environment record, not a portable, hash-locked dependency specification. Establish a separate clean environment for release testing.

## Publication gates

- Preserve exact historical snapshots; no re-freeze or overwrite. `.gitattributes` disables newline normalization for provenance-sensitive source files. `pytest.ini` restricts default discovery; `-B`/`PYTHONDONTWRITEBYTECODE` remain necessary to prevent Python caches.
- Keep large benchmark data, archives and serialized model files out of normal Git history. Review staged files, secret-scan and check file sizes before commit. Preserve original raw inputs and trusted models separately; use versioned external artifacts and checksums when publication rights and hosting are confirmed.
- Review the staged public README, select a license with the author, verify simulator version and dependency provenance, and validate a fresh environment before enabling CI and tagging a release. Do not initialize a new unrelated history or force-push over an existing public repository.
- New regression tests invoke the production collector with mocked I/O, windows and physics validation, not real simulator inference. They cover valid full/smoke inventories and four invalid full cases. They do not substitute for original frozen archive verification.
