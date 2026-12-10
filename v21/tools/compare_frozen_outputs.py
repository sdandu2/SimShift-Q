"""Read-only comparison of V17-B outputs, ignoring gzip container metadata."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

EXPECTED = {f'{seed}_{kind}.csv.gz' for seed in (31, 43, 73) for kind in ('point','quantile','risk')} | {'physical_seed_losses.csv','physical_mean_losses.csv','summary.csv','paired.csv','risk_operating_points.csv','primary.json','REPORT.md'}


def digest(path, decompress=False):
    with (gzip.open(path, 'rb') if decompress and path.suffix == '.gz' else path.open('rb')) as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect(root):
    provenance = json.loads((root / 'provenance.json').read_text(encoding='utf-8'))
    hashes = provenance.pop('output_sha256')
    if set(hashes) != EXPECTED or {p.name for p in root.iterdir()} != EXPECTED | {'provenance.json'}:
        raise ValueError(f'Unexpected output inventory: {root}')
    for name, expected in hashes.items():
        if digest(root / name) != expected:
            raise ValueError(f'Invalid stored output digest: {root / name}')
    return provenance


def compare(old, new):
    if old.resolve() == new.resolve():
        raise ValueError('Use two distinct result directories')
    if inspect(old) != inspect(new):
        raise ValueError('Evaluation provenance differs (excluding output digests)')
    bad = sorted(n for n in EXPECTED if digest(old / n, True) != digest(new / n, True))
    print(f'MATCHED OUTPUTS: {len(EXPECTED)-len(bad)} / {len(EXPECTED)}')
    print('DIFFERENCES:', bad)
    return 1 if bad else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('replayed', type=Path)
    args = parser.parse_args()
    raise SystemExit(compare(args.original, args.replayed))
