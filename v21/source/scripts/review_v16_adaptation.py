"""V16-A5: inference-ledger review and development-only alert operating points."""
from pathlib import Path
import argparse, hashlib, json, shutil, tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('results/benchmarks/v16_dynamic_adaptation_development')
OUT=Path('results/benchmarks/v16_adaptation_review')
KEY=['cohort','family','run_id','forecast_origin_bin']
MODELS=['dynamic_patch_warm','dynamic_patch_scratch','dynamic_histgb','patchtst_shared','last_value','rolling_5_median','rolling_history_quantile']
RISKS=['dynamic_risk_warm','dynamic_tree_risk']
BUDGETS=(.01,.05)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verified(folder):
    p=json.loads((folder/'provenance.json').read_text())
    hashes=p['output_sha256']
    if set(hashes)|{'provenance.json'}!={f.name for f in folder.iterdir()}:raise ValueError('Inventory mismatch')
    for n,h in hashes.items():
        if Path(n).name!=n or sha(folder/n)!=h:raise ValueError('Changed file: '+n)
    return p

def aligned(df,models,keys,truth):
    if not set(models)<=set(df.model):raise ValueError('Missing model')
    a=df[df.model==models[0]].set_index(keys).sort_index()
    if a.index.has_duplicates:raise ValueError('Duplicate keys')
    for n in models[1:]:
        b=df[df.model==n].set_index(keys).sort_index()
        if b.index.has_duplicates or not a.index.equals(b.index) or not a[truth].equals(b[truth]):raise ValueError('Unaligned '+n)
    return df[df.model.isin(models)].copy()

def pair(df,metric,reference,candidate):
    runs=df.groupby(['cohort','family','run_id','model'])[metric].mean()
    fam=runs.groupby(['cohort','family','model']).mean().unstack('model')
    rows=[]
    for c,g in fam.groupby(level='cohort'):
        if g[[reference,candidate]].isna().any().any():raise ValueError('Missing paired family')
        v=(g[reference]-g[candidate]).to_numpy();rng=np.random.default_rng(31)
        b=v[rng.integers(0,len(v),(20000,len(v)))].mean(1)
        rows.append(dict(cohort=c,metric=metric,reference=reference,candidate=candidate,gain=v.mean(),ci_low=np.quantile(b,.025),ci_high=np.quantile(b,.975),families=len(v),wins=int((v>0).sum())))
    return rows

def rates(z,p,t):
    z=np.asarray(z,bool);p=np.asarray(p,float)
    if not z.any() or z.all():raise ValueError('Both classes required')
    h=p>=t;tp=int((h&z).sum());fp=int((h&~z).sum());fn=int(z.sum())-tp;tn=int((~z).sum())-fp
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,sensitivity=tp/(tp+fn),fpr=fp/(fp+tn),precision=tp/(tp+fp) if tp+fp else np.nan,ap=average_precision_score(z,p))

def select_threshold(z,p,budget):
    # Complete score ties move together. Select largest TP count within budget,
    # then smallest FP count, then largest threshold. No shifted input accepted.
    z=np.asarray(z,bool);p=np.asarray(p,float)
    if not z.any() or z.all() or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid selection input')
    order=np.argsort(-p,kind='stable');s=p[order];y=z[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.cumsum(y)[ends];fp=np.cumsum(~y)[ends]
    options=[(0,0,float(np.nextafter(1.,2.)))]+[(int(a),-int(b),float(t)) for a,b,t in zip(tp,fp,s[ends]) if b<=budget*(~z).sum()+1e-12]
    return max(options)[2]

def alerts(r):
    rows=[]
    for n in RISKS:
        g=r[(r.model==n)&r.eligible];s=g[g.cohort=='validation_in_range']
        thresholds=[('fixed_0p5',.5)]+[(f'inrange_fpr_{b:g}',select_threshold(s.zero,s.probability,b)) for b in BUDGETS]
        for label,t in thresholds:
            for c,h in g.groupby('cohort'):
                rows.append(dict(model=n,policy=label,threshold=t,cohort=c,**rates(h.zero,h.probability,t)))
    return pd.DataFrame(rows)

def review(p,q,r):
    p=aligned(p,MODELS,KEY+['horizon_step'],['actual','scheduled_active','case','seed','regime'])
    q=aligned(q,['dynamic_quantile_warm','rolling_history_quantile','patchtst_quantile'],KEY+['horizon_step'],['actual','scheduled_active','case','seed','regime'])
    r=aligned(r,RISKS,KEY,['zero','eligible','case','seed','regime'])
    for frame,cols in [(p,['actual','predicted']),(q,['actual','q10','q50','q90']),(r,['probability'])]:
        if not np.isfinite(frame[cols].to_numpy()).all():raise ValueError('Nonfinite ledger')
    if (p.predicted<0).any() or (p.loc[p.scheduled_active<=.5,'predicted']!=0).any():raise ValueError('Invalid point predictions')
    if ((q.q10<0)|(q.q10>q.q50)|(q.q50>q.q90)).any() or (q.loc[q.scheduled_active<=.5,['q10','q50','q90']]!=0).any().any():raise ValueError('Invalid quantiles')
    if not r.probability.between(0,1).all():raise ValueError('Invalid probabilities')
    p['ae']=(p.predicted-p.actual).abs();q['interval_score']=q.q90-q.q10+10*(q.q10-q.actual).clip(lower=0)+10*(q.actual-q.q90).clip(lower=0)
    rows=[]
    for ref in MODELS[1:]:
        for label,g in [('all',p),('active_fault',p[(p.scheduled_active>.5)&(p.case!='sham')]),('active_sham',p[(p.scheduled_active>.5)&(p.case=='sham')])]:
            for x in pair(g,'ae',ref,MODELS[0]):rows.append(dict(stratum=label,**x))
    for ref in ['rolling_history_quantile','patchtst_quantile']:
        for x in pair(q[q.scheduled_active>.5],'interval_score',ref,'dynamic_quantile_warm'):rows.append(dict(stratum='active_all',**x))
    return pd.DataFrame(rows),alerts(r)

def check_inventory(p,q,r):
    for frame,models,n,keys in [(p,MODELS,28800,KEY+['horizon_step']),(q,['dynamic_quantile_warm','rolling_history_quantile','patchtst_quantile'],28800,KEY+['horizon_step']),(r,RISKS,5760,KEY)]:
        for model in models:
            a=frame[frame.model==model]
            if len(a)!=n or a.duplicated(keys).any() or a.run_id.nunique()!=192 or a.family.nunique()!=16:raise ValueError('Unexpected ledger grid: '+model)
            for c,g in a.groupby('cohort'):
                if c not in ('validation_in_range','validation_shift') or len(g)!=n//2 or g.family.nunique()!=8 or g.run_id.nunique()!=96:raise ValueError('Unexpected cohort grid')
            if set(a.forecast_origin_bin)!=set(range(16,46)):raise ValueError('Unexpected origins')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['evaluate','verify']);args=parser.parse_args()
    import run_v16_dynamic_adaptation as A
    _,_,meta=A.audit(ROOT);src=ROOT/SOURCE;out=ROOT/OUT
    prov=verified(src)
    if any(prov.get(k)!=v for k,v in meta.items()) or prov.get('smoke') is not False or prov.get('validation_windows')!=5760:raise ValueError('A4 provenance mismatch')
    source_hash=sha(src/'provenance.json');script_hash=sha(Path(__file__))
    if args.stage=='verify':
        m=verified(out)
        if m['a4_provenance_sha256']!=source_hash or m['script_sha256']!=script_hash:raise ValueError('Review provenance mismatch')
        print('V16-A5 VERIFIED — DEVELOPMENT ONLY');return
    if out.exists():raise FileExistsError(out)
    p,q,r=[pd.read_csv(src/n) for n in ('predictions.csv','quantiles.csv','risk_windows.csv')]
    check_inventory(p,q,r);pairs,ops=review(p,q,r)
    if sha(src/'provenance.json')!=source_hash:raise ValueError('A4 changed during review')
    verified(src)
    tmp=Path(tempfile.mkdtemp(prefix='.v16a5_',dir=out.parent))
    try:
        pairs.to_csv(tmp/'paired.csv',index=False,lineterminator='\n');ops.to_csv(tmp/'alert_operating_points.csv',index=False,lineterminator='\n')
        report='# V16-A5 — adaptation diagnostics, DEVELOPMENT ONLY\n\nNo training or simulation. Equal run then family weights; exploratory 20,000 family bootstrap draws. In-range threshold selection maximizes true positives subject to 1% or 5% empirical false-positive budgets; ties kept together. Shifted metrics evaluated at those unchanged thresholds. These are reused development cohorts, not independent operating-point validation; budget need not transfer. Alert counts are overlapping eligible windows, not distinct outage events.\n\nPaired comparisons (positive favors candidate):\n'+pairs.to_string(index=False)+'\n\nAlert operating points:\n'+ops.to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());(tmp/'provenance.json').write_text(json.dumps(dict(role='V16A5_DEVELOPMENT_ONLY',a4_provenance_sha256=source_hash,script_sha256=script_hash,output_sha256={f.name:sha(f) for f in tmp.iterdir()}),indent=2))
        if out.exists():raise FileExistsError(out)
        tmp.rename(out);print(report);print('Saved:',out)
    finally:
        if tmp.exists():shutil.rmtree(tmp)

if __name__=='__main__':main()
