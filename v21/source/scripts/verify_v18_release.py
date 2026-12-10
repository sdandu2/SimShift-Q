"""Read-only offline verification of the published V17-B result archive."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = 'b66e1f2353ffbbe23f872c1cde69f349731c52a0eb8e051abaf7872d4a405709'
REFERENCE = '13a787c269edcf3dd03eb46b2d960cb55d75b81376ad41785fdfd33aef07144f'
PLAN = '1997552b4e9c8a43d9d49f6ef0e83832dcdb51db727bf414408992153476c002'
COMPLETE = '1e1ae30cbe4ee327a8791a5103356493b0b8191db49077c357c2b5724646b41f'
EXPECTED = {f'{s}_{k}.csv.gz' for s in (31,43,73) for k in ('point','quantile','risk')} | {'physical_seed_losses.csv','physical_mean_losses.csv','summary.csv','paired.csv','risk_operating_points.csv','primary.json','REPORT.md'}

def verify(path, root=ROOT):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != EXPECTED | {'provenance.json'}:
            raise ValueError('Unexpected archive inventory')
        raw = z.read('provenance.json')
        if hashlib.sha256(raw).hexdigest() != PROVENANCE:
            raise ValueError('Provenance differs from the verified V17-B archive')
        p = json.loads(raw)
        if (p['reference_lock_sha256'],p['plan_sha256'],p['complete_sha256']) != (REFERENCE,PLAN,COMPLETE) or p['smoke'] is not False or set(p['output_sha256']) != EXPECTED:
            raise ValueError('Frozen identifiers differ')
        for name,h in p['output_sha256'].items():
            with z.open(name) as f:
                if hashlib.file_digest(f,'sha256').hexdigest() != h:
                    raise ValueError('Output mismatch: '+name)
        for name,h in p['source_sha256'].items():
            with (root/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest() != h:
                    raise ValueError('Source mismatch: '+name)
        return json.loads(z.read('primary.json'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive),indent=2))
    print('V18 OFFLINE VERIFIED: 16 outputs, 3 source files, pinned provenance')
    print('Offline result verification only; no simulator, checkpoint or input archive verification.')
