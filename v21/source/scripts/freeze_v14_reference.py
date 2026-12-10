"""Preserve the reviewed V14-D4 development reference; never fit or score models."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

D4 = Path('results/benchmarks/v14_adaptive_forecasting')
DEST = Path('results/benchmarks/v14_reference_frozen')
PLAN = '64ecc84229b8506a1ecf639b97531c331f04ac453bc7c607839a9f385b6e9a24'
REVIEWED_PROVENANCE = '60cc942e76e3ae35d675cf941dba547234847bbd00c2c173e0f69a4a48d024c8'
PROTOCOL = 'docs/V14E_REFERENCE_PROTOCOL.md'
SCRIPT = 'scripts/freeze_v14_reference.py'
UPSTREAM = {'generation_lock_sha256':'results/benchmarks/v14_generation_lock/lock.json',
            'trace_ledger_sha256':'data/v14_development/trace_files_sha256.json'}
SELECTION = {'primary_forecast':'hurdle_history','direct_comparator':'histgb_history_16',
             'secondary_forecasts':['hurdle_hybrid','attenuate_history_1p0','hurdle_physics'],
             'separate_warning_probability':'risk_physics','warning_threshold':0.5,
             'risk_min_active_bins':2,'history_bins':16,'horizon_bins':5,'bin_ms':5,
             'development_origins':[24,45]}

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def checked_path(root, relative):
    p=Path(relative)
    if p.is_absolute() or '..' in p.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'Invalid relative path: {relative}')
    resolved=(root/p).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes root: {relative}')
    return resolved

def check_hashes(root, ledger):
    for rel,sha in ledger.items():
        if digest(checked_path(root,rel))!=sha:
            raise AssertionError(f'Hash mismatch: {rel}')

def reviewed_outputs(folder):
    folder=Path(folder)
    if digest(folder/'provenance.json')!=REVIEWED_PROVENANCE:
        raise AssertionError('D4 provenance does not match the reviewed full run')
    p=read(folder/'provenance.json')
    if p['role']!='V14_DEVELOPMENT_ONLY_NOT_FROZEN_TEST' or p['quick_smoke'] is not False or p['v14_plan_sha256']!=PLAN:
        raise AssertionError('Unexpected D4 role or plan')
    check_hashes(folder,p['output_sha256'])
    return p

def preflight(root):
    root=Path(root).resolve()
    p=reviewed_outputs(root/D4)
    check_hashes(root,p['source_sha256'])
    for key,rel in UPSTREAM.items():
        if digest(root/rel)!=p[key]:raise AssertionError(f'D4 upstream mismatch: {rel}')
    # Existing verifier checks V13 locks, V14 generation and all trace files.
    from simshift_q.benchmarks.v14_generation import verify_traces
    frame=verify_traces(root)
    if len(frame)!=768 or frame.seed.nunique()!=64:raise AssertionError('Unexpected development cohort')
    return p

def snapshot(root, p):
    root=Path(root).resolve(); dest=root/DEST
    if dest.exists():raise FileExistsError('Reference already exists; use verify')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.v14_reference_',dir=dest.parent))
    try:
        def copy(src,rel):
            target=checked_path(stage,rel);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target)
        for rel in [*p['output_sha256'],'provenance.json']:
            copy(checked_path(root/D4,rel),'development/'+rel)
        for rel in [*p['source_sha256'],*UPSTREAM.values(),PROTOCOL,SCRIPT]:
            copy(checked_path(root,rel),'source_snapshot/'+rel)
        # Re-check copies against archived provenance rather than trusting copy success.
        reviewed_outputs(stage/'development')
        check_hashes(stage/'source_snapshot',p['source_sha256'])
        for key,rel in UPSTREAM.items():
            if digest(stage/'source_snapshot'/rel)!=p[key]:raise AssertionError('Copied upstream mismatch')
        lock={'role':'V14_DEVELOPMENT_REFERENCE_NOT_HELD_OUT_TEST', 'plan_sha256':PLAN,
              'reviewed_provenance_sha256':REVIEWED_PROVENANCE,'selection':SELECTION,
              'files':{f.relative_to(stage).as_posix():digest(f) for f in sorted(stage.rglob('*')) if f.is_file()}}
        (stage/'lock.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError('Reference appeared during snapshot')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return verify(root)

def verify(root):
    dest=Path(root)/DEST; lock=read(dest/'lock.json')
    if lock['role']!='V14_DEVELOPMENT_REFERENCE_NOT_HELD_OUT_TEST' or lock['plan_sha256']!=PLAN or lock['reviewed_provenance_sha256']!=REVIEWED_PROVENANCE or lock['selection']!=SELECTION:
        raise AssertionError('Reference selection changed')
    actual={p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file()}-{'lock.json'}
    if actual!=set(lock['files']):raise AssertionError('Reference files added or removed')
    check_hashes(dest,lock['files'])
    p=reviewed_outputs(dest/'development')
    check_hashes(dest/'source_snapshot',p['source_sha256'])
    for key,rel in UPSTREAM.items():
        if digest(dest/'source_snapshot'/rel)!=p[key]:raise AssertionError('Reference upstream snapshot mismatch')
    return lock

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=['preflight','freeze','verify']);a.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=a.parse_args()
    root=args.root.resolve()
    if args.stage=='preflight':
        p=preflight(root);print('V14-E PREFLIGHT PASSED:',len(p['output_sha256']),'reviewed outputs; original trace and model provenance verified')
    else:
        lock=snapshot(root,preflight(root)) if args.stage=='freeze' else verify(root)
        print('V14-E REFERENCE VERIFIED:',lock['selection']['primary_forecast'],len(lock['files']),'protected files')
    print('DEVELOPMENT REFERENCE ONLY — no training, simulation or held-out evaluation')

if __name__=='__main__':main()
