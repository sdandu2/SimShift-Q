"""V16-F: freeze graph-development reference and candidate evaluation rules, no fitting."""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('results/benchmarks'); DEST=BASE/'v16_reference_frozen'
D2=Path('data/v16_topology_development')
V15=BASE/'v15_reference_frozen/lock.json'
ROLE='V16F_DYNAMIC_GRAPH_REFERENCE_DEVELOPMENT_ONLY'
PLAN='e9609d66582a5984e2638eb5f6d752988c4346704ffe96e2e683b8932acb405b'
COMPLETE='204938ca06640a62b5c6046569d7827bfe22c818bc45dc9dc36c521ad034d2be'
OLD='309ee75f840e9a6522584d0abca071ca8215e77612c44025546d3c561a619627'
STAGES={'e1':('v16_graph_forecast_development','V16E1_GRAPH_FORECAST_DEVELOPMENT_ONLY','cd072001e4d7fa2ee1a20ee26ecc2529ca6aaa9f84159301c5f93e02b6fe93bc',18),'e2':('v16_graph_replication_development','V16E2_GRAPH_REPLICATION_DEVELOPMENT_ONLY','525586932782197be747e00809d36ebeca9fbb3b632b6f20edc34a9d1d11f8c8',21),'e3':('v16_graph_policy_review','V16E3_GRAPH_POLICY_REVIEW_DEVELOPMENT_ONLY',None,4)}
E3_SOURCES={'scripts/review_v16_graph_policies.py':'80631a52377daa82aa45a5c5667fc099d7143c6e0dfba1be87d25125c122929c','docs/V16E3_GRAPH_POLICY_REVIEW.md':'ff33f4e6ff684d76ff98e44fcf12f9f0eea57eb4cfb73176ed8d912fec79120b','tests/test_v16_graph_policies.py':'99df74e3a52c731db2e801149cbb42b30a7d054cf9cec28d901839b4de8370e3'}
SEEDS=(31,43,73); MODES=('graph_transformer','adjacency_free')
SELECTION=dict(point='adjacency_free_guarded',point_primary_reference='last_value',point_comparators=['rolling_16','zero','adjacency_free_median','adjacency_free_anchored','graph_transformer_guarded','graph_transformer','adjacency_free','histgb_pooled'],graph_ablation=['graph_transformer','adjacency_free'],risk='graph_transformer',risk_reference='adjacency_free',risk_comparators=['histgb_pooled','train_prevalence'],risk_probability='raw_uncalibrated',risk_threshold_primary_diagnostic=0.5,alert_budgets=[.01,.05],interval='rolling_16',interval_comparators=list(MODES),quantiles=[.1,.5,.9],guard_history_mean_max=1.,anchor_weight=.5,history_bins=16,horizon_bins=5,bin_ms=5,origins=[16,45],risk_min_active_bins=2,training_seeds=list(SEEDS),seed_aggregation='mean individual seed losses, not ensemble',primary_endpoint='active-step MAE gain versus persistence on fresh unseen-topology cohort',weighting='equal steps within run, equal runs within graph family, equal graph families within physical setting, equal physical settings; mean seed losses before bootstrap',bootstrap_draws=20000,bootstrap_seed=31,primary_success='lower endpoint of two-sided 95% paired physical-setting bootstrap interval > 0',secondary_endpoints=['physical-shift active MAE','point bias','graph ablation active MAE','risk AP and AUROC','Brier and log loss','fixed-threshold confusion metrics','active interval score, pinball, coverage, width'],no_refit=True,development_only=True)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):Path(p).write_bytes((json.dumps(value,indent=2,sort_keys=True)+'\n').encode())
def checked(root,rel):
    s=str(rel);p=Path(s)
    if not s or p.is_absolute() or '..' in p.parts or '\\' in s or ':' in s:raise ValueError('Unsafe path '+s)
    q=root/p
    if not q.resolve().is_relative_to(root.resolve()):raise ValueError('Escaping path '+s)
    return q

def add(root,files,rel,expected=None):
    rel=Path(rel).as_posix();h=sha(checked(root,rel))
    if expected is not None and h!=expected:raise ValueError('Hash mismatch '+rel)
    if rel in files and files[rel]!=h:raise ValueError('Conflicting hash '+rel)
    files[rel]=h

def archives(root,files):
    for k,(name,role,pin,n) in STAGES.items():
        d=BASE/name;p=read(root/d/'provenance.json');add(root,files,d/'provenance.json',pin)
        if p['role']!=role or p['plan_sha256']!=PLAN or p['reference_lock_sha256']!=OLD:raise ValueError('Wrong reference '+k)
        if k!='e3' and (p['smoke'] is not False or p['complete_sha256']!=COMPLETE):raise ValueError('Not full D2 evaluation '+k)
        if k=='e2' and (p['training_seeds']!=list(SEEDS) or p['e1_provenance_sha256']!=STAGES['e1'][2]):raise ValueError('E2 linkage')
        if k=='e3' and (p['e2_provenance_sha256']!=STAGES['e2'][2] or p['source_sha256']!=E3_SOURCES):raise ValueError('E3 linkage')
        ledger=p['output_sha256']
        if len(ledger)!=n or set(ledger)|{'provenance.json'}!={x.name for x in (root/d).iterdir()}:raise ValueError('Archive inventory '+k)
        for rel,h in ledger.items():
            if Path(rel).name!=rel:raise ValueError('Unexpected archive path')
            add(root,files,d/rel,h)
        for rel,h in p['source_sha256'].items():add(root,files,rel,h)
    for seed in SEEDS:
        for m in MODES:
            path=BASE/STAGES['e1' if seed==31 else 'e2'][0]/(f'{m}.pt' if seed==31 else f'{seed}_{m}.pt')
            if path.as_posix() not in files:raise ValueError('Missing frozen checkpoint')

def thresholds(root):
    path=root/BASE/STAGES['e3'][0]/'risk_operating_points.csv';out={}
    with path.open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            if r['topology']!='all':continue
            key=f"{r['training_seed']}/{r['model']}/{r['policy']}";v=float(r['threshold'])
            if not 0<=v<=1.0000000000000002 or (key in out and out[key]!=v):raise ValueError('Inconsistent risk threshold')
            out[key]=v
    expected={f'{s}/{m}/{p}' for s in SEEDS for m in MODES for p in ('fixed_0p5','inrange_fpr_0.01','inrange_fpr_0.05')}
    if set(out)!=expected or any(v!=.5 for k,v in out.items() if k.endswith('/fixed_0p5')):raise ValueError('Threshold inventory')
    return out

def gather(root):
    files={};archives(root,files);add(root,files,V15,OLD)
    add(root,files,D2/'plan.json',PLAN);add(root,files,D2/'complete.json',COMPLETE);add(root,files,D2/'lock.json')
    p=read(root/D2/'complete.json');plan=read(root/D2/'plan.json')
    if p['plan_sha256']!=PLAN or p['runs']!=768 or len(p['families'])!=64 or plan['smoke'] or set(p['families'])!={f['family'] for f in plan['families']}:raise ValueError('D2 completion mismatch')
    for rel,h in p['summary_sha256'].items():add(root,files,D2/rel,h)
    for fam,h in p['families'].items():add(root,files,D2/'families'/fam/'provenance.json',h)
    for rel,h in plan['source_sha256'].items():add(root,files,rel,h)
    # Full source closure, not raw simulation traces or earlier frozen snapshot copies.
    for folder,patterns in [('src/simshift_q',('*.py',)),('configs',('*.yaml','*.yml','*.json')),('scripts',('*.py',)),('tests',('test_v16*.py',)),('docs',('V16*.md',))]:
        for pat in patterns:
            for path in (root/folder).rglob(pat):
                if path.is_file():add(root,files,path.relative_to(root))
    for rel in ('pyproject.toml','requirements-benchmarks.txt','README.md'):
        if (root/rel).is_file():add(root,files,rel)
    return files

def preflight(root):
    # Existing full audit verifies upstream data and original source provenance.
    for script in ('freeze_v15_reference.py','run_v16_graph_replication.py','review_v16_graph_policies.py'):
        subprocess.run([sys.executable,str(root/'scripts'/script),'verify'],cwd=root,check=True)
    return gather(root)

def check_snapshot(snap,files):
    actual={p.relative_to(snap).as_posix() for p in snap.rglob('*') if p.is_file()}
    if not files or actual!=set(files):raise ValueError('Snapshot inventory mismatch')
    for rel,h in files.items():
        if sha(checked(snap,rel))!=h:raise ValueError('Snapshot corruption '+rel)

def verify(root):
    dest=root/DEST;lock=read(dest/'lock.json');snap=dest/'snapshot'
    if lock['role']!=ROLE or lock['selection']!=SELECTION:raise ValueError('Frozen protocol differs')
    if {p.name for p in dest.iterdir()}!={'lock.json','snapshot'}:raise ValueError('Unexpected freeze inventory')
    check_snapshot(snap,lock['files'])
    if gather(snap)!=lock['files'] or thresholds(snap)!=lock['risk_thresholds']:raise ValueError('Frozen provenance differs')
    return lock

def freeze(root,files):
    dest=root/DEST
    if dest.exists():raise FileExistsError('Reference already exists; use verify')
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v16_reference_',dir=dest.parent))
    try:
        snap=tmp/'snapshot'
        for rel in files:
            target=checked(snap,rel);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(checked(root,rel),target)
        check_snapshot(snap,files)
        if gather(snap)!=files:raise ValueError('Copied provenance differs')
        write(tmp/'lock.json',dict(role=ROLE,selection=SELECTION,risk_thresholds=thresholds(snap),files=files))
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return verify(root)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('preflight','freeze','verify'));a=p.parse_args()
    if a.stage=='preflight':print('V16-F PREFLIGHT PASSED:',len(preflight(ROOT)),'files');return
    if a.stage=='freeze' and (ROOT/DEST).exists():raise FileExistsError('Reference already exists; use verify')
    lock=freeze(ROOT,preflight(ROOT)) if a.stage=='freeze' else verify(ROOT)
    print('V16-F REFERENCE VERIFIED:',lock['selection']['point'],len(lock['files']),'protected files')
    print('Reference lock SHA256:',sha(ROOT/DEST/'lock.json'))
    print('DEVELOPMENT REFERENCE ONLY — no fitting, simulation or held-out evaluation')
if __name__=='__main__':main()
