# V21 — Frozen evaluation reproduction

## Verified scope

Author-run audit, December 2026: a fresh clone of `v1.0.0-rc.1` downloaded the public release assets, restored 5,153 files in seven original directories, installed the captured Windows Python 3.12 package versions in a new venv, and ran V17-B on CPU (PyTorch 2.15.0+cpu). All three frozen seeds (31, 43, 73) ran; the 1,248 full and 84 smoke input runs passed integrity checks. The archived smoke evaluation was reused as required by V17-B. All 16 regenerated evaluation outputs matched the restored originals byte-for-byte after decompressing gzip ledgers. This is an author-reported local reproduction, not an independent third-party certification. Earlier fresh-clone offline statistical analysis and replay using the original environment also passed.

| Primary endpoint | Replayed result |
| --- | ---: |
| Persistence active-step MAE | 2.3123586309523807 |
| Guarded adjacency-free active-step MAE | 2.083624663380167 |
| Absolute gain | 0.22873396757221398 |
| Relative gain (%) | 9.89180330898786 |
| Paired 95% interval | [0.14374829156909283, 0.30896997170086116] |
| Improved physical settings | 19/20 |
| Decision | CRITERION_MET |

The source, original frozen models and original simulation inputs are preserved. This verifies frozen inference and statistical reproduction, not simulator generation or model training from scratch. GPU and cross-platform inference equivalence are not established. Captured dependency versions are not a wheel-hash lock. The final manuscript is withheld.

## Download and restore on Windows

Requires Git, GitHub CLI, Python 3.12 and 3.13, network access and sufficient disk space. Only load serialized models from trusted sources. Run the blocks in order in one PowerShell session. The checkout must be new; do not use the original development directory. Stop if any command fails. The release tag pins the evaluated source; the comparison tool is available on the updated main branch or in the documentation update.

```powershell
$ErrorActionPreference = 'Stop'
$root = "$HOME\Projects\SimShift-Q-Public-Replay"
$bundle = "$root\artifacts"
if (Test-Path $root) { throw 'Choose a new checkout path' }
git -c core.autocrlf=false clone --branch v1.0.0-rc.1 https://github.com/sdandu2/SimShift-Q.git $root
if ($LASTEXITCODE) { throw 'Clone failed' }
gh release download v1.0.0-rc.1 --repo sdandu2/SimShift-Q --dir $bundle --pattern 'SimShift-Q_V21_Frozen_Artifacts_*.zip' --pattern 'manifest*' --pattern 'environment.json' --pattern 'artifacts.py'
if ($LASTEXITCODE) { throw 'Download failed' }
if ((Get-FileHash "$bundle\manifest.json").Hash -ne '9867459a6a933c61c5f7bd02e068127950ed932da6d31b534e3ce7702f30efa9') { throw 'Manifest mismatch' }
if ((Get-FileHash "$bundle\artifacts.py").Hash -ne 'a4bcfc0fdb14806a687188b972a38efe89e3ba81dc3703d548fb897d56756106') { throw 'Restore utility mismatch' }
py -3.13 -B "$bundle\artifacts.py" restore --bundle $bundle --root "$root\v21\source"
if ($LASTEXITCODE) { throw 'Restore failed' }
```

Assets: [frozen ZIP](https://github.com/sdandu2/SimShift-Q/releases/download/v1.0.0-rc.1/SimShift-Q_V21_Frozen_Artifacts_001.zip), [manifest](https://github.com/sdandu2/SimShift-Q/releases/download/v1.0.0-rc.1/manifest.json), [manifest checksum](https://github.com/sdandu2/SimShift-Q/releases/download/v1.0.0-rc.1/manifest.sha256), [environment](https://github.com/sdandu2/SimShift-Q/releases/download/v1.0.0-rc.1/environment.json), [restore utility](https://github.com/sdandu2/SimShift-Q/releases/download/v1.0.0-rc.1/artifacts.py), [archived predictions](https://github.com/sdandu2/SimShift-Q/releases/download/v1.0.0-rc.1/SimShift-Q_V17B_Results.zip).

## Install dependencies

```powershell
Set-Location "$root\v21\source"
Remove-Item Env:PYTHONPATH,Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
py -3.12 -m venv "$root\.venv"
if ($LASTEXITCODE) { throw 'venv failed' }
$py = "$root\.venv\Scripts\python.exe"
$cap = Get-Content 'research/v18/environment-capture.json' -Raw | ConvertFrom-Json
& $py -m pip install "pip==$(($cap.packages | Where-Object name -eq 'pip').version)" "setuptools==$(($cap.packages | Where-Object name -eq 'setuptools').version)"
if ($LASTEXITCODE) { throw 'Bootstrap failed' }
& $py -m pip install -r research/v18/requirements-windows-py312.txt
if ($LASTEXITCODE) { throw 'Dependencies failed' }
& $py -m pip install --no-deps --no-build-isolation --editable .
if ($LASTEXITCODE) { throw 'Package installation failed' }
& $py -m pip check
if ($LASTEXITCODE) { throw 'Dependency check failed' }
```

## Verify and replay

```powershell
& $py -B -c "import sys,torch,simshift_q; from pathlib import Path; assert Path(simshift_q.__file__).resolve().is_relative_to(Path('src').resolve()); print(sys.executable,torch.__version__,simshift_q.__file__)"
if ($LASTEXITCODE) { throw 'Incorrect import' }
& $py -B scripts/run_v17_frozen_evaluation.py verify
if ($LASTEXITCODE) { throw 'Original verification failed' }
if (Test-Path "$root\original-evaluation") { throw 'Backup exists' }
Move-Item 'results/benchmarks/v17_frozen_confirmation' "$root\original-evaluation" -ErrorAction Stop
& $py -B scripts/run_v17_frozen_evaluation.py evaluate
if ($LASTEXITCODE) { throw 'Replay failed' }
```

Do not repeat the move after the backup exists. If replay fails, retain the backup and inspect the failure before retrying. Never regenerate locks or tune on confirmation data. The comparison utility is a documentation-update addition, not part of the original RC tag. Once the documentation update has been merged, fetch it from main without changing any protected scientific source:

```powershell
Set-Location $root
git fetch origin main
if ($LASTEXITCODE) { throw 'Fetch failed' }
git restore --source origin/main -- v21/tools/compare_frozen_outputs.py
if ($LASTEXITCODE) { throw 'Comparison utility unavailable' }
& $py -B v21/tools/compare_frozen_outputs.py "$root\original-evaluation" "$root\v21\source\results\benchmarks\v17_frozen_confirmation"
if ($LASTEXITCODE) { throw 'Output comparison failed' }
```

Expected: `MATCHED OUTPUTS: 16 / 16` and `DIFFERENCES: []`. The comparison checks each archive's stored output hashes and provenance, then compares decompressed gzip contents and raw non-gzip bytes; gzip container metadata is not required to match. Any difference returns a nonzero exit code. The exact 16-output match was observed using the equivalent earlier comparison in the author-run audit; this enhanced comparator is a separate utility.
