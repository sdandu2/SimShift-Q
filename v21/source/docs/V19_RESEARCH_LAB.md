# V19 — SimShift-Q Research Laboratory (Node edition)

A standalone React + TypeScript + Vite frontend and TypeScript Node.js backend. No Streamlit, FastAPI, Python UI service, or changes to the research virtual environment. Requires Node.js 22.13+ and npm. Node runs the backend with native type stripping. The new `web/lab` directory is separate from the optional V19-A Python-backed prototype.

## Install from a patch

Extract this archive to a temporary directory and run `node install_lab.mjs <SimShift-Q root>`. The installer checks the three provenance-bound source hashes and every patch file hash; it refuses to overwrite modified files. The archive itself is not a data bundle. Keep the previously verified `SimShift-Q_V17B_Results.zip`.

From the project root:

```powershell
$env:SIMSHIFT_ARCHIVE = "$HOME\Downloads\SimShift-Q_V17B_Results.zip"
npm --prefix web/lab install
npm --prefix web/lab test
npm --prefix web/lab run build
npm --prefix web/lab start
```

Open http://127.0.0.1:4190 after the server prints its URL. One Node process serves the compiled frontend and all API endpoints. Stop it with Ctrl+C. For frontend development, run `npm --prefix web/lab run dev` in another shell while the backend runs, then open http://127.0.0.1:5190. The development proxy uses port 4190. Use Node 22.13 or later, not a Python server. `PORT` optionally changes the production port. No GPU is required.

## Interactive sections

- Overview: immutable primary result, confidence interval, ranked active-step MAE, signed gains, alert operating points and interval coverage.
- Network atlas: graph edge diagrams corresponding to the declared chain, diamond, ring, branch and chorded-ring graphs in the research source. Node selection inspects graph degree and role. Diagram positions are schematic, not geographical or simulated trajectories.
- Forecast laboratory: select an actual simulation run, a training seed and one of the two documented origins (16 or 45). Replay its five archived future steps with any of the 12 predictors, persistence, observed targets, and the independent Rolling 16 prediction interval. The first example is selected by case, not by performance. The original history is not part of the results archive; no artificial history is rendered. Individual ledger scans can take several seconds; recent windows are cached.
- Model benchmark: filter by cohort, topology/subgroup and seed; compare active-step MAE and paired physical-setting differences.
- Risk and uncertainty: use the archived eligible raw scores for a single seed/model, apply an exploratory threshold, and calculate empirical confusion counts, recall, FPR and precision. Frozen threshold presets are available where defined. Archived frozen operating points, discrimination, probability quality and interval coverage remain distinct from the slider.
- Research archive: verification scope and frozen identifiers.

## Integrity and limits

The Node service reads the ZIP directly using a restricted ZIP32 reader (stored/deflate entries only; no extraction). It verifies the pinned provenance digest, exactly 16 recorded output hashes, and all three local source hashes before loading data. This is offline result integrity verification, not simulator, checkpoint, or input reauthentication. The UI is read-only and no new simulation, training, calibration, or confirmation is performed. The cohort filters never change the primary endpoint. Secondary intervals are descriptive and unadjusted. Threshold exploration is post-hoc and is not a deployment recommendation. The service binds to localhost for local research use; do not expose directly as a public service. A large archive is held in memory, risk ledgers are loaded on demand, and forecast lookups scan the compressed ledgers. Public deployment, rate limits, and artifact hosting are deferred to V21.

## Validation

`npm test` uses the real V17-B archive. It verifies the exact primary result and aggregate inventory, tests all available filter combinations, matches raw score confusion counts against frozen operating points including topology subgroups, retrieves all 12 models and five aligned steps, and checks read-only HTTP behavior. Five tests passed in the build environment. TypeScript/TSX syntax was checked. npm registry DNS failed in that environment, so the real React production build, complete dependency-based frontend type checking, and browser/visual verification remain local acceptance gates. There is no lockfile until `npm install` runs successfully. Preserve the generated `package-lock.json` for the eventual release.

### Release Candidate Acceptance Audit (0.14.0)

After `npm run build`, run `npm run audit:browser` from `web/lab`. The default Quick Audit checks all ten pages at laptop and mobile sizes (20 layout checks), reuses the SPA within each viewport, exercises the existing lab workflows plus scope reset and share-link behavior, and captures the homepage and failures only. It has a three-minute overall time budget, short action timeouts, and writes `audit-results/quick/report.json`. A timeout or failed check is an incomplete acceptance, not a pass. For full screenshots and all five viewport sizes, use `npm run audit:browser:full`; output is under `audit-results/full/`, with an eight-minute budget. These budgets are limits rather than measured execution times. The audit starts its own verified server on port 4191. Use `$env:SIMSHIFT_BROWSER_CHANNEL = "msedge"` to use installed Microsoft Edge without another Chromium download, or omit that setting if Playwright Chromium is already installed. Existing installed npm dependencies suffice for this upgrade. Use the full audit and manual inspection before public release if issues remain. See the experience document for acceptance scope.
