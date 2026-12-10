"""V16-E3: fixed observable-history fallback and risk operating points; development only."""
from __future__ import annotations
import argparse, hashlib, json, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
E2=Path('results/benchmarks/v16_graph_replication_development')
OUT=Path('results/benchmarks/v16_graph_policy_review')
PIN='525586932782197be747e00809d36ebeca9fbb3b632b6f20edc34a9d1d11f8c8'
ROLE='V16E3_GRAPH_POLICY_REVIEW_DEVELOPMENT_ONLY'
SEEDS=(31,43,73)
COHORTS={'validation_in_range':4320,'validation_physical_shift':4320,'validation_topology_shift':5760}
MODES=('graph_transformer','adjacency_free')
BASE=('last_value','rolling_16','zero')
MODELS=(*BASE,*(m+s for m in MODES for s in ('','_median','_anchored')))
KEY=['training_seed','cohort','topology','physical_id','family','run_id','origin','step']
SOURCES=('scripts/review_v16_graph_policies.py','docs/V16E3_GRAPH_POLICY_REVIEW.md','tests/test_v16_graph_policies.py')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def audit(root):
    d=root/E2;p=json.loads((d/'provenance.json').read_text(encoding='utf-8'))
    if sha(d/'provenance.json')!=PIN or p['smoke'] or p['training_seeds']!=list(SEEDS):raise ValueError('Unexpected E2 provenance')
    if {f.name for f in d.iterdir()}!=set(p['output_sha256'])|{'provenance.json'}:raise ValueError('E2 inventory mismatch')
    for name,h in p['output_sha256'].items():
        if sha(d/name)!=h:raise ValueError('E2 corruption: '+name)
    for name,h in p['source_sha256'].items():
        if sha(root/name)!=h:raise ValueError('E2 source mismatch: '+name)
    return d,dict(role=ROLE,e2_provenance_sha256=PIN,reference_lock_sha256=p['reference_lock_sha256'],plan_sha256=p['plan_sha256'],source_sha256={s:sha(root/s) for s in SOURCES})
def guard(anchor,rolling,band):
    if not np.isin(band,['0_to_1','gt1_to_5','gt5']).all():raise ValueError('Unknown history band')
    return np.where(np.asarray(band)=='0_to_1',rolling,anchor)
def wide_points(p,full=True):
    cols=KEY+['phase','history_band','actual','active']
    if p.duplicated(KEY+['model']).any() or set(p.model)!=set(MODELS):raise ValueError('Point key/model mismatch')
    if not np.isfinite(p[['actual','predicted']].to_numpy()).all() or (p[['actual','predicted']]<0).any().any():raise ValueError('Invalid counts')
    if (p.loc[~p.active,'predicted']!=0).any() or (p.loc[~p.active,'actual']!=0).any():raise ValueError('Inactive count')
    # Every model must share the same actual, mask, phase and history band.
    meta=p[cols].drop_duplicates()
    if meta.duplicated(KEY).any():raise ValueError('Point metadata mismatch')
    w=p.pivot(index=KEY,columns='model',values='predicted').reset_index().merge(meta,on=KEY,validate='one_to_one')
    if w[list(MODELS)].isna().any().any():raise ValueError('Missing point predictions')
    if full:
        counts=w.groupby(['training_seed','cohort'],observed=True).size().to_dict()
        if counts!={(s,c):5*n for s in SEEDS for c,n in COHORTS.items()}:raise ValueError('Point inventory mismatch')
        if not w.groupby(['training_seed','run_id','origin'],observed=True).step.agg(lambda s:set(s)==set(range(1,6))).all():raise ValueError('Horizon mismatch')
        if not w.groupby(['training_seed','run_id'],observed=True).origin.agg(lambda s:set(s)==set(range(16,46))).all():raise ValueError('Origin mismatch')
        if w[[*KEY[1:],'phase','history_band','actual','active']].drop_duplicates().duplicated(KEY[1:]).any():raise ValueError('Seed metadata mismatch')
    for m in MODES:
        if not np.allclose(w[m+'_anchored'],.5*(w[m+'_median']+w.last_value),atol=2e-5,rtol=0):raise ValueError('Anchor replay mismatch')
        w[m+'_guarded']=guard(w[m+'_anchored'],w.rolling_16,w.history_band)
    return w

def paired(g):
    g=np.asarray(g,float);rng=np.random.default_rng(31)
    lo,hi=np.quantile(g[rng.integers(len(g),size=(20000,len(g)))].mean(1),[.025,.975])
    return dict(gain=g.mean(),ci_low=lo,ci_high=hi,physical_groups=len(g),wins=int((g>0).sum()))

def point_review(w):
    models=(*MODELS,*(m+'_guarded' for m in MODES));w=w[w.active].copy();summ=[];pairs=[]
    # Phase is used only for reporting. No gate depends on phase, topology or target.
    for stratum,df in [('all',w),*list(w.groupby('phase',observed=True))]:
        if df.empty:continue
        keys=['training_seed','cohort','topology','physical_id','family','run_id']
        ae=df[list(models)].sub(df.actual,axis=0).abs();ae[keys]=df[keys]
        run=ae.groupby(keys,observed=True)[list(models)].mean().reset_index();fam=run.groupby(keys[:-1],observed=True)[list(models)].mean().reset_index()
        for topo,t in [('all',fam),*list(fam.groupby('topology',observed=True))]:
            phys=t.groupby(['training_seed','cohort','physical_id'],observed=True)[list(models)].mean().reset_index()
            if not phys.groupby(['cohort','physical_id'],observed=True).training_seed.agg(lambda s:set(s)==set(SEEDS)).all():raise ValueError('Unmatched seed groups')
            avg=phys.groupby(['cohort','physical_id'],observed=True)[list(models)].mean().reset_index();avg['training_seed']='mean_over_seeds'
            phys['training_seed']=phys.training_seed.astype(str);both=pd.concat([phys,avg],ignore_index=True)
            for (seed,cohort),a in both.groupby(['training_seed','cohort'],observed=True):
                tag=dict(training_seed=seed,cohort=cohort,topology=topo,phase=stratum)
                for m in models:summ.append(dict(**tag,model=m,mae=a[m].mean(),physical_groups=len(a)))
                for ref,cand in [('adjacency_free_guarded','graph_transformer_guarded'),*((r,m+'_guarded') for m in MODES for r in (*BASE,m+'_anchored',m+'_median'))]:pairs.append(dict(**tag,reference=ref,candidate=cand,**paired(a[ref]-a[cand])))
    return pd.DataFrame(summ),pd.DataFrame(pairs)

def select_threshold(prob,truth,budget):
    p=np.asarray(prob,float);y=np.asarray(truth,bool)
    if not 0<=budget<=1 or not y.any() or y.all() or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid threshold inputs')
    order=np.argsort(-p,kind='stable');p=p[order];y=y[order]
    ends=np.r_[np.flatnonzero(p[1:]!=p[:-1]),len(p)-1];tp=np.cumsum(y)[ends];fp=np.cumsum(~y)[ends];allowed=np.flatnonzero(fp<=budget*(~y).sum())
    # No-alert always admissible. Maximize TP; then minimize FP; then highest threshold.
    if not len(allowed) or tp[allowed].max()==0:return float(np.nextafter(1.,2.))
    i=min(allowed,key=lambda i:(-tp[i],fp[i],-p[ends[i]]));return float(p[ends[i]])
def risk_review(r,full=True):
    k=[x for x in KEY if x!='step'];meta=k+['eligible','zero'];
    if set(r.model)!=set(MODES) or r.duplicated(k+['model']).any() or r[meta].drop_duplicates().duplicated(k).any():raise ValueError('Risk ledger mismatch')
    if not np.isfinite(r.probability).all() or not r.probability.between(0,1).all():raise ValueError('Risk probabilities')
    if full and r.groupby(['training_seed','cohort','model']).size().to_dict()!={(s,c,m):n for s in SEEDS for c,n in COHORTS.items() for m in MODES}:raise ValueError('Risk inventory mismatch')
    r=r[r.eligible];rows=[]
    for (seed,m),t in r.groupby(['training_seed','model']):
        cal=t[t.cohort=='validation_in_range'];pol={'fixed_0p5':.5,**{f'inrange_fpr_{b}':select_threshold(cal.probability,cal.zero,b) for b in (.01,.05)}}
        for cohort,c in t.groupby('cohort'):
            for topo,a in [('all',c),*list(c.groupby('topology'))]:
                y=a.zero.to_numpy(bool);p=a.probability.to_numpy(float)
                for policy,threshold in pol.items():
                    pred=p>=threshold;tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&~y).sum())
                    rows.append(dict(training_seed=seed,model=m,policy=policy,threshold=threshold,cohort=cohort,topology=topo,tp=tp,fp=fp,fn=fn,tn=tn,sensitivity=tp/(tp+fn) if tp+fn else np.nan,fpr=fp/(fp+tn) if fp+tn else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,ap=average_precision_score(y,p) if y.any() else np.nan,auroc=roc_auc_score(y,p) if y.any() and not y.all() else np.nan))
    return pd.DataFrame(rows)
def read_points(path):
    cols=KEY+['phase','history_band','actual','active','model','predicted'];parts=[]
    # Categorical strings keep the 1.94M-row ledger compact.
    types={c:'category' for c in ['cohort','topology','physical_id','family','run_id','phase','history_band','model']}
    p=pd.read_csv(path,usecols=cols,dtype=types)
    return wide_points(p)
def verify(dest,meta):
    p=json.loads((dest/'provenance.json').read_text(encoding='utf-8'))
    expected={'point_summary.csv','point_paired.csv','risk_operating_points.csv','REPORT.md'}
    if any(p.get(k)!=v for k,v in meta.items()) or set(p['output_sha256'])!=expected or {f.name for f in dest.iterdir()}!=expected|{'provenance.json'}:raise ValueError('E3 provenance mismatch')
    for f,h in p['output_sha256'].items():
        if sha(dest/f)!=h:raise ValueError('E3 corruption '+f)
def evaluate(root,d,meta):
    dest=root/OUT
    if dest.exists():raise FileExistsError(dest)
    w=read_points(d/'point_predictions.csv');s,p=point_review(w);r=risk_review(pd.read_csv(d/'risk_predictions.csv'))
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.v16e3_',dir=dest.parent))
    try:
        for name,t in [('point_summary',s),('point_paired',p),('risk_operating_points',r)]:t.to_csv(tmp/(name+'.csv'),index=False,lineterminator='\n')
        report='# V16-E3 — fixed history guard and alert diagnostics, DEVELOPMENT ONLY\n\nNo fitting or simulation. Guard uses rolling median when observed 16-bin mean <=1, otherwise existing 50:50 anchored median. All phases and topologies use same rule. Phase labels used for analysis only. Seed-averaged losses, not ensemble. Risk thresholds chosen per seed/model on in-range development only; shifted budgets not guaranteed. Overlapping windows, not events. Exploratory paired physical-setting intervals.\n\n'
        report+=s[(s.training_seed=='mean_over_seeds')&(s.phase=='all')].to_string(index=False)+'\n\n'+p[(p.training_seed=='mean_over_seeds')&(p.phase=='all')&(p.topology=='all')].to_string(index=False)+'\n\n'+r[r.topology=='all'].to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());(tmp/'provenance.json').write_text(json.dumps(dict(**meta,output_sha256={f.name:sha(f) for f in tmp.iterdir()}),indent=2,sort_keys=True),encoding='utf-8');verify(tmp,meta)
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','evaluate','verify']);a=p.parse_args();d,meta=audit(ROOT)
    if a.stage=='audit':print(json.dumps(meta,indent=2));return
    if a.stage=='evaluate':evaluate(ROOT,d,meta)
    verify(ROOT/OUT,meta);print('V16-E3 VERIFIED — DEVELOPMENT ONLY')
if __name__=='__main__':main()
