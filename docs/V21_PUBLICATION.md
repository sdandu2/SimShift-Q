# V21 publication gates

The clean code-only branch starts from `main` rather than the older milestone-21-reproducibility branch. The older branch includes a manuscript that was intended to be withheld. Do not merge that branch. After reviewing the replacement, the owner may delete the old remote branch; this does not guarantee removal of previously published commits from caches, forks, or direct SHA access. Consult GitHub support if sensitive material needs purging. No history rewriting or remote branch deletion is automated.

## Release checklist

- Review the new branch diff, check for credentials and confirm rights to redistribute the source, figures and archives.
- Choose reuse terms for original code and data separately. MIT is a possible code license, not an automatic grant; review adapted third-party source and notices first. Keep the Phase 1 license-decision document. No LICENSE file is added without an explicit decision.
- Run root CI on the clean branch and merge the reviewed pull request only after checks pass.
- Use `v21/tools/publish_release.py` to create a **draft prerelease** with the verified original prediction archive. Review the draft, then publish it from GitHub. The version `v1.0.0-rc.1` describes a release candidate, not complete end-to-end reproducibility.
- Run the archive reproduction workflow with the published release tag. The original frozen weights and simulation data are now published separately; integrity verification and clean Windows CPU replay passed. Redistribution and licensing decisions remain the author's responsibility. Do not regenerate locks or fit on the confirmation set.
- Generate a final tag only after a fresh-clone verification, original artifact restoration and any required hardware-independent checks. The final research paper and LaTeX files are deliberately excluded.

## Frozen artifacts published and replayed

See `v21/source/docs/V17A_CONFIRMATION.md`, `v21/source/docs/V17B_FROZEN_EVALUATION.md` and `v21/README.md`. Restore the exact V16-F 291-file reference (including six neural checkpoints and HistGB), V16 development data, V15 reference, V17-A sealed confirmation and smoke plans/results, and the corresponding environments. Keep generated data and serialized models out of ordinary Git history; verify trusted checkpoints before loading. A new simulation is not a substitute for the sealed archive.

See [V21 frozen replay evidence and instructions](V21_FROZEN_REPLAY.md). All 16 decompressed output files matched in the clean replay. No from-scratch training, fresh simulation generation or hardware equivalence claim is made.
