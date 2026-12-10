# SimShift-Q

**Machine learning for quantum network forecasting under distribution shift**

**[Explore the live research lab](https://sdandu2.github.io/SimShift-Q/)** · [Download research artifacts](https://github.com/sdandu2/SimShift-Q/releases/tag/v1.0.0-rc.1) · [Reproduce the results](docs/V21_FROZEN_REPLAY.md)

SimShift-Q studies how well classical forecasting models predict entanglement delivery in simulated quantum repeater networks when network topology or physical conditions change. The project uses SeQUeNCe 1.3.1, matched temporal transformers and independent confirmation experiments. It is a research prototype, not a deployed quantum network controller.

## Results at a glance

| Research measure | Result |
| --- | ---: |
| V16 development simulations | 768 |
| Independent V17 confirmation simulations | 1,248 |
| Total development and confirmation simulations | 2,016 |
| Forecasting methods compared | 12 |
| Primary topology-shift MAE reduction vs persistence | **9.89%** |
| Matched physical settings improved | **19/20** |

![Independent topology-shift benchmark](v21/evidence/figures/03_point_benchmark.png)

The guarded adjacency-free forecast reduced active-bin MAE from **2.312359 to 2.083625 pairs per 5-ms bin**. The paired 95% bootstrap interval for the absolute gain was [0.143748, 0.308970], using 20 matched physical settings across four five-router graphs excluded from fitting. Neither raw neural point head beat persistence under topology shift. The graph transformer ranked zero-delivery events best (AUROC 0.9207), but threshold transfer under physical shift was poor. These are simulation results, not hardware validation.

## Research approach

The model forecasts the next 25 ms from 80 ms of history and the known request schedule. Both spatial variants have the same parameter count and temporal encoder; only the aggregation neighborhood changes. The frozen forecasting policy combines the learned median with persistence, falling back to a history median for sparse histories. Development and independent confirmation are separated; confirmation is not used to refit the models.

## Reproduce the evidence

Start with the [V21 reproducibility guide](v21/README.md). Download the [V17-B results archive](https://github.com/sdandu2/SimShift-Q/releases/download/v1.0.0-rc.1/SimShift-Q_V17B_Results.zip) and check its SHA-256 against [the archive manifest](v21/archive_sha256.txt). The [frozen artifact bundle](https://github.com/sdandu2/SimShift-Q/releases/tag/v1.0.0-rc.1) contains the sealed datasets, original checkpoints and restoration utility.

**Frozen inference reproduced in a clean Windows CPU environment:** the author restored 5,153 verified files from the public release into a fresh tagged checkout, installed the recorded dependency versions in a new Python 3.12 virtual environment (PyTorch 2.15.0+cpu), and reran the three frozen training seeds. All 16 evaluation outputs matched the originals byte-for-byte after decompressing gzip ledgers. See the [clean replay guide and evidence](docs/V21_FROZEN_REPLAY.md).

Windows PowerShell, from the repository root (Python 3.13 for analysis, Python 3.12 for source validation, Node 22.13+ for the lab):

```powershell
$archive = (Resolve-Path "$HOME/Downloads/SimShift-Q_V17B_Results.zip").Path
py -3.13 v21/tools/check_release.py --archive $archive --all
```

This installs analysis dependencies in a temporary environment, checks 16 archived output hashes and 3 source hashes, reproduces the primary statistics, runs the Windows source-only test profile and tests/builds the web lab using the committed dependency lockfile. It does **not** regenerate the original simulations or retrain the frozen models. Previous validation recorded 333 source tests passed (39 artifact-dependent tests deselected) and 46 web tests passed; see [validation evidence](v21/evidence/v21_validation.json).

## Interactive research lab

**Live on GitHub Pages:** [Launch the SimShift-Q Research Lab](https://sdandu2.github.io/SimShift-Q/). The [deployment workflow](https://github.com/sdandu2/SimShift-Q/actions/runs/48455197704) passed production build, static data export and desktop/mobile browser smoke checks. The static build serves verified archived research data; it does not perform live inference or quantum simulation. See [Pages deployment](v21/README.md#github-pages-deployment).

![SimShift-Q local research lab homepage](v21/evidence/figures/10_website_preview.png)

The lab provides archived forecast playback, topology comparisons, risk threshold exploration and benchmark analysis. The network routing activity is a classical graph demonstration. The image shows the recorded local release-candidate preview of the interface. The live lab uses the same archived research data; all 30 forecast origins for each of 1,248 runs and three training seeds are available (112,320 archived windows).

```powershell
$env:SIMSHIFT_ARCHIVE = (Resolve-Path "$HOME/Downloads/SimShift-Q_V17B_Results.zip").Path
Set-Location v21/source/web/lab
npm ci
npm run build
npm start
```

Open http://127.0.0.1:4190.

## Repository guide

| Path | Contents |
| --- | --- |
| `v21/source/` | Provenance-preserving V18 source and V19 web lab |
| `v21/evidence/` | Reproduced statistics, figures and recorded verification logs |
| `v21/tools/` | Reproduction and publication utilities |
| `src/`, `configs/`, `notebooks/`, `results/` | Original Phase 1 experiments retained for continuity |
| `docs/PHASE1_README.md` | Original Phase 1 overview |
| `docs/REPRODUCIBILITY.md` | Original V11 reproduction instructions |

## Scope and citation

The independent study uses single-request static routes and networks of at most five router slots. The archived results can be verified separately from reproducing the original data generation and model fitting. Frozen inference with the original sealed inputs and weights has been reproduced; simulation generation and training from scratch, GPU parity and cross-platform inference have not been verified. The final manuscript is withheld pending author approval. The earlier Phase 1 manuscript remains in the repository. See [CITATION.cff](CITATION.cff) and [licensing decisions](docs/V21_PUBLICATION.md); no new reuse license is assumed.
