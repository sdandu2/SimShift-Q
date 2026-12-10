"""V15-F: immutable development snapshot, no fitting or new evaluation."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import tempfile

BASE = Path('results/benchmarks')
DEST = BASE/'v15_reference_frozen'
V14 = BASE/'v14_reference_frozen'
EX = BASE/'v15_foundation_exchange'
LEDGER = Path('data/v14_development/trace_files_sha256.json')
GEN = BASE/'v14_generation_lock/lock.json'
SCRIPT = 'scripts/freeze_v15_reference.py'
PROTOCOL = 'docs/V15F_REFERENCE_PROTOCOL.md'
STAGES = {
 'a':('v15_lightweight_development','V15_DEVELOPMENT_ONLY_NOT_HELD_OUT_TEST'),
 'b':('v15_transformer_development','V15B_DEVELOPMENT_ONLY_NOT_HELD_OUT_TEST'),
 'd1':('v15_transformer_hurdle_development','V15D1_DEVELOPMENT_ONLY'),
 'd2':('v15_modular_development','V15D2_DEVELOPMENT_ONLY'),
 'd3':('v15_risk_calibration_development','V15D3_DEVELOPMENT_ONLY'),
 'd4':('v15_quantile_development','V15D4_DEVELOPMENT_ONLY'),
 'c1':('v15_foundation_development','V15C1_DEVELOPMENT_ONLY'),
 'e1':('v15_foundation_review','V15E1_DEVELOPMENT_ONLY'),
 'e2':('v15_compute_development','V15E2_DEVELOPMENT_ONLY'),
}
PINNED = {'b':'d1531f856a6d68b14a121fb6d7afc126ccb6a76009afd23fcd15c640e6f2e55b',
          'd1':'85652783b20ce66688ce3aa3fe636864ef13c5ee56736d7b0b05492a8ee30974'}
LINKS = {'b':{'v15a_provenance_sha256':'a'}, 'd1':{'v15b_provenance_sha256':'b'},
         'd2':{'d1_provenance_sha256':'d1'}, 'd3':{'d1_provenance_sha256':'d1'},
         'd4':{'d3_provenance_sha256':'d3'}, 'c1':{'d4_sha256':'d4'},
         'e1':{'c1_sha256':'c1'}, 'e2':{'c1_sha256':'c1','e1_sha256':'e1'}}
REVISIONS={'chronos2':'29ec3766d36d6f73f0696f85560a422f50e8498c',
           'timesfm25':'1d952420fba87f3c6dee4f240de0f1a0fbc790e3'}
SELECTION={'throughput_candidate':'patchtst_external_hurdle',
           'mandatory_simple_baseline':'rolling_history_quantile',
           'direct_transformer':'patchtst_shared','uncertainty_candidate':'patchtst_quantile',
           'risk_candidate':'joint_transformer_risk','risk_probability_policy':'raw_uncalibrated',
           'risk_comparators':['history_risk','risk_physics'],
           'point_comparators':['tcn','histgb_history_16','hurdle_history','last_value'],
           'zero_shot_comparators':['chronos2','timesfm25'],
           'history_bins':16,'horizon_bins':5,'bin_ms':5,'development_origins':[24,45],
           'risk_min_active_bins':2,'seed':31}
ROLE='V15_DEVELOPMENT_REFERENCE_NOT_HELD_OUT_TEST'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def checked(root,rel):
    rel=str(rel);p=Path(rel)
    if p.is_absolute() or '..' in p.parts or '\\' in rel or ':' in rel:raise ValueError(f'Unsafe path: {rel}')
    q=(root/p).resolve()
    if not q.is_relative_to(root.resolve()):raise ValueError(f'Escaping path: {rel}')
    return q

def check(root,ledger):
    if not ledger:raise ValueError('Empty hash ledger')
    for rel,d in ledger.items():
        if sha(checked(root,rel))!=d:raise ValueError(f'Hash mismatch: {rel}')

def folder(k):return BASE/STAGES[k][0]

def gather(root):
    """Verify provenance links and enumerate only full-run artifacts, not smoke data."""
    root=Path(root).resolve();files={};provs={}
    def add(rel,d=None):
        rel=Path(rel).as_posix();actual=sha(checked(root,rel))
        if d is not None and actual!=d:raise ValueError(f'Hash mismatch: {rel}')
        if rel in files and files[rel]!=actual:raise ValueError(f'Conflicting hash: {rel}')
        files[rel]=actual
    for rel in (LEDGER,GEN,SCRIPT,PROTOCOL,'scripts/freeze_v14_reference.py','scripts/benchmark_v15_compute.py','scripts/review_v15_foundations.py'):
        add(rel)
    for k,(_,role) in STAGES.items():
        d=folder(k);p=read(root/d/'provenance.json');provs[k]=p;add(d/'provenance.json',PINNED.get(k))
        if p['role']!=role or p.get('quick_smoke',False) is not False or p.get('seed',31)!=31:raise ValueError(f'Invalid role, seed or smoke: {k}')
        if k in ('a','b','d1','d3','d4') and p.get('quick_smoke') is not False:raise ValueError(f'Missing full-run marker: {k}')
        if k in ('d2','e2') and p.get('training') is not False:raise ValueError(f'Unexpected fitting: {k}')
        if not p['output_sha256']:raise ValueError(f'Empty output ledger: {k}')
        for rel,h in p['output_sha256'].items():
            checked(root/d,rel);add(d/rel,h)
        if k not in ('e1','e2'):
            if not p['source_sha256']:raise ValueError(f'Empty source ledger: {k}')
            for rel,h in p['source_sha256'].items():add(rel,h)
        for key,up in LINKS.get(k,{}).items():
            if p[key]!=files[(folder(up)/'provenance.json').as_posix()]:raise ValueError(f'Broken upstream link: {k}/{key}')
        for key,rel in [('reference_lock_sha256',V14/'lock.json'),('trace_ledger_sha256',LEDGER),('generation_lock_sha256',GEN)]:
            if key in p:add(rel,p[key])
    add('scripts/review_v15_foundations.py',provs['e1']['review_script_sha256'])
    add('scripts/benchmark_v15_compute.py',provs['e2']['script_sha256'])
    for rel in ('history.npz','input_manifest.json'):add(EX/rel)
    meta=read(root/EX/'input_manifest.json')
    if meta['role']!=STAGES['c1'][1] or meta['rows']!=4224 or meta['d4_sha256']!=files[(folder('d4')/'provenance.json').as_posix()] or meta['source_sha256']!=provs['c1']['source_sha256']:raise ValueError('Foundation export metadata differs')
    add(EX/'history.npz',meta['input_sha256'])
    for name,rev in REVISIONS.items():
        m=provs['c1']['models'][name]
        if m['revision']!=rev or m['smoke'] is not False or not m['weights_sha256'] or m['input_sha256']!=meta['input_sha256']:raise ValueError(f'Foundation model provenance differs: {name}')
        add(EX/f'{name}.npz',m['output_sha256'])
    # Verify and preserve the complete previously frozen V14 bundle.
    api=runpy.run_path(str(root/'scripts/freeze_v14_reference.py'));v=api['verify'](root)
    add(V14/'lock.json')
    for rel,h in v['files'].items():add(V14/rel,h)
    # Supplement recorded source hashes with the current package/configuration closure.
    for directory,patterns in [('src/simshift_q',('*.py',)),('configs',('*.yaml','*.yml','*.json'))]:
        for pattern in patterns:
            for p in (root/directory).rglob(pattern):
                if p.is_file():add(p.relative_to(root))
    for rel in ('pyproject.toml','README.md'):
        if (root/rel).is_file():add(rel)
    return files

def preflight(root):
    files=gather(root)
    # Existing E2 loader performs the full V14 trace and ledger alignment audit;
    # no timed calls, training, or simulation are invoked here.
    api=runpy.run_path(str(root/'scripts/benchmark_v15_compute.py'))
    policies,n=api['load'](root)
    if n!=4224 or len(policies)!=9:raise ValueError('Unexpected E2 workload')
    import csv
    with (root/folder('e2')/'local_resources.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    if {r['model'] for r in rows}!=set(policies) or len(rows)!=9:raise ValueError('Compute policy inventory differs')
    for r in rows:
        kind=policies[r['model']][4];err=float(r['replay_max_abs_error'])
        if not 0<=err<=(2e-5 if kind=='risk' else 2e-4):raise ValueError('Invalid replay evidence')
        for rel in filter(None,r['checkpoint_files'].split(';')):
            if rel not in files:raise ValueError(f'Unprotected checkpoint: {rel}')
    return files

def verify(root):
    dest=Path(root).resolve()/DEST;lock=read(dest/'lock.json')
    if lock['role']!=ROLE or lock['selection']!=SELECTION:raise ValueError('Reference protocol changed')
    snap=dest/'snapshot';actual={p.relative_to(snap).as_posix() for p in snap.rglob('*') if p.is_file()}
    if actual!=set(lock['files']):raise ValueError('Reference files added or removed')
    check(snap,lock['files'])
    if gather(snap)!=lock['files']:raise ValueError('Snapshot provenance differs')
    return lock

def freeze(root,files):
    root=Path(root).resolve();dest=root/DEST
    if dest.exists():raise FileExistsError('Reference exists; use verify')
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15_reference_',dir=dest.parent))
    try:
        snap=stage/'snapshot'
        for rel,h in files.items():
            src=checked(root,rel);target=checked(snap,rel);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
        check(snap,files)
        if gather(snap)!=files:raise ValueError('Copied provenance differs')
        lock=dict(role=ROLE,selection=SELECTION,files=files)
        (stage/'lock.json').write_text(json.dumps(lock,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        if dest.exists():raise FileExistsError('Reference appeared during copy')
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return verify(root)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('stage',choices=['preflight','freeze','verify']);a.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);x=a.parse_args();root=x.root.resolve()
    if x.stage=='preflight':print('V15-F PREFLIGHT PASSED:',len(preflight(root)),'files')
    else:
        lock=freeze(root,preflight(root)) if x.stage=='freeze' else verify(root)
        print('V15-F REFERENCE VERIFIED:',lock['selection']['throughput_candidate'],len(lock['files']),'protected files')
        print('Reference lock SHA256:',sha(root/DEST/'lock.json'))
    print('DEVELOPMENT REFERENCE ONLY — no fitting, simulation or held-out evaluation')
if __name__=='__main__':main()
