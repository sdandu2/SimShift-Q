"""V16-B4: archived joint-service diagnostics and causal lead-time gate."""
from pathlib import Path
import argparse, tempfile, shutil
import numpy as np
import pandas as pd
import run_v16_joint_service as B

ROOT=B.ROOT
OUT=Path('results/benchmarks/v16_joint_service_review')
ROLE='V16B4_SERVICE_REVIEW_DEVELOPMENT_ONLY'
SOURCES=('scripts/review_v16_joint_service.py','docs/V16B4_SERVICE_REVIEW.md')
KEY=['domain','cohort','family','seed','case','run_id','forecast_origin_bin','horizon_step']
MODELS=('joint_transformer','joint_histgb','last_value','rolling_5','rolling_16','schedule_rate')
DERIVED=('joint_lead_gate','tree_lead_gate','a4_plus_joint_gate','rolling16_plus_joint_gate')


def audit(root):
    ad,ap,wd,wp,meta=B.audit(root)
    p=B.R.verified(root/B.OUT)
    if p.get('smoke') is not False or any(p.get(k)!=v for k,v in meta.items()):raise ValueError('B3 archive provenance mismatch')
    if any(f['start_ms']-f['submit_ms']<20 for f in wp['families']):raise ValueError('Lead-time assumption invalid')
    return ad,ap,wd,wp,dict(role=ROLE,b3_provenance_sha256=B.T.DS.sha(root/B.OUT/'provenance.json'),reference_lock_sha256=meta['reference_lock_sha256'],lead_ms=20,source_sha256={r:B.T.DS.sha(root/r) for r in SOURCES})


def lead_gate(schedule, feasible):
    """No observed submission implies no competing service for first 20 ms.
    Never use actual admission, domain, or future counts to decide the gate.
    """
    if schedule.ndim!=3 or schedule.shape[1:]!=(5,7) or feasible.shape!=(len(schedule),5,2):raise ValueError('Unexpected input shape')
    submitted=schedule[:,:,3]>.5
    if not np.all(submitted==submitted[:,:1]):raise ValueError('Inconsistent observed submission')
    g=feasible[:,:,1].copy();g[:,:4]&=submitted[:,:4]
    return g


def decode(d,ledger):
    n=len(d[-1]);info=d[-1].loc[d[-1].index.repeat(5)].reset_index(drop=True).assign(horizon_step=np.tile(np.arange(1,6),n))
    idx=pd.MultiIndex.from_frame(info[KEY]);y=d[3];mask=d[4];actual=d[5];known=d[1][:,:,5]>.5
    if idx.has_duplicates or set(ledger.model)!=set(MODELS)|{'a4_primary_only'}:raise ValueError('Unexpected models/keys')
    out={}
    for model in (*MODELS,'a4_primary_only'):
        parts=[]
        for k,target in enumerate(('primary','competing','total') if model!='a4_primary_only' else ('primary',)):
            a=ledger[(ledger.model==model)&(ledger.target==target)].set_index(KEY)
            if len(a)!=len(idx) or a.index.has_duplicates or not a.index.difference(idx).empty:raise ValueError('Misaligned ledger: '+model+' '+target)
            a=a.reindex(idx);truth=y[:,:,k] if k<2 else y.sum(-1)
            if not np.array_equal(a.actual.to_numpy(),truth.ravel()):raise ValueError('Truth mismatch')
            for col,expected in [('primary_active',mask[:,:,0]),('competing_actual_active',actual),('competing_known_active',known)]:
                if not np.array_equal(a[col].to_numpy(),expected.ravel()):raise ValueError('Stratum mismatch: '+col)
            p=a.predicted.to_numpy(float).reshape(n,5)
            if not np.isfinite(p).all() or (p<0).any() or (k<2 and np.any(p[~mask[:,:,k]]!=0)):raise ValueError('Invalid predictions')
            parts.append(p)
        if model=='a4_primary_only':out[model]=parts[0]
        else:
            if not np.allclose(parts[2],parts[0]+parts[1],atol=3e-5,rtol=0):raise ValueError('Aggregate inconsistency')
            out[model]=np.stack(parts[:2],axis=-1)
    if len(ledger)!=len(idx)*(3*len(MODELS)+1):raise ValueError('Unexpected ledger rows')
    return info,out


def compose(d,pred):
    g=lead_gate(d[1],d[4]);y=d[3][:,:,1]
    # Truth is checked only after the gate is computed, never used to choose it.
    if (y[~g]!=0).any():raise ValueError('Observed competing delivery violates lead-time assumption')
    out={}
    for name,source in [('joint_lead_gate','joint_transformer'),('tree_lead_gate','joint_histgb')]:
        p=pred[source].copy();p[:,:,1]*=g;out[name]=p
    for name,source in [('a4_plus_joint_gate','a4_primary_only'),('rolling16_plus_joint_gate','rolling_16')]:
        p=out['joint_lead_gate'].copy();p[:,:,0]=pred[source] if source=='a4_primary_only' else pred[source][:,:,0];out[name]=p
    return out,g


def review(d,ledger):
    info,pred=decode(d,ledger);derived,g=compose(d,pred);y=d[3];actual=d[5];known=d[1][:,:,5]>.5
    base=info.assign(primary_active=d[4][:,:,0].ravel(),competing_actual_active=actual.ravel(),competing_known_active=known.ravel(),lead_blocked=(d[4][:,:,1]&~g).ravel())
    rows=[]
    for model,p in {**pred,**derived}.items():
        for k,target in enumerate(('primary','competing','total') if model!='a4_primary_only' else ('primary',)):
            a=y[:,:,k] if k<2 else y.sum(-1);v=p if model=='a4_primary_only' else p[:,:,k] if k<2 else p.sum(-1)
            rows.append(base.assign(model=model,target=target,actual=a.ravel(),predicted=v.ravel(),ae=np.abs(v-a).ravel()))
    full=pd.concat(rows,ignore_index=True);summaries=[];pairs=[]
    groups=[('all',full),('active_primary',full[full.primary_active & (full.target=='primary')]),('admitted_competing',full[full.competing_actual_active & (full.target=='competing')]),('known_competing',full[full.competing_known_active & (full.target=='competing')]),('inactive_competing',full[~full.competing_actual_active & (full.target=='competing')])]
    for stratum,frame in groups:
        runs=frame.groupby(['domain','cohort','target','family','run_id','model']).ae.mean()
        fam=runs.groupby(level=[0,1,2,3,5]).mean()
        summaries.append(fam.groupby(level=[0,1,2,4]).agg(['mean','count']).reset_index().assign(stratum=stratum))
        for (dom,coh,target),t in fam.unstack('model').groupby(level=[0,1,2]):
            candidates=[('joint_transformer',r) for r in ('joint_histgb','last_value','rolling_5','rolling_16','schedule_rate','a4_primary_only')]+[('joint_lead_gate','joint_transformer'),('tree_lead_gate','joint_histgb')]+[(c,r) for c in DERIVED[2:] for r in ('joint_transformer','joint_histgb','rolling_5','rolling_16','schedule_rate','joint_lead_gate')]
            for c,r in candidates:
                if c not in t or r not in t or (r=='a4_primary_only' and target!='primary'):continue
                if t[[r,c]].isna().any().any():raise ValueError('Unpaired families')
                v=(t[r]-t[c]).to_numpy();rng=np.random.default_rng(31);bs=v[rng.integers(0,len(v),(20000,len(v)))].mean(1)
                pairs.append(dict(domain=dom,cohort=coh,target=target,stratum=stratum,reference=r,candidate=c,gain=v.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),families=len(v),wins=int((v>0).sum())))
    gate=base.assign(actual_competing=y[:,:,1].ravel()).groupby(['domain','cohort','horizon_step']).agg(steps=('lead_blocked','size'),blocked=('lead_blocked','sum'),blocked_positive=('actual_competing',lambda x: int(((x>0)&base.loc[x.index,'lead_blocked']).sum()))).reset_index()
    return dict(point_summary=pd.concat(summaries,ignore_index=True),paired=pd.DataFrame(pairs),gate_audit=gate,derived_predictions=full[full.model.isin(DERIVED)].copy())


def save(root,meta,res):
    dest=root/OUT;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    tmp=Path(tempfile.mkdtemp(prefix='.v16b4_',dir=dest.parent))
    try:
        for k,v in res.items():v.to_csv(tmp/f'{k}.csv',index=False,lineterminator='\n')
        s=res['point_summary'];p=res['paired'];report='# V16-B4 — service diagnostics, DEVELOPMENT ONLY\n\nNo fitting or simulation. Lead gate uses only observed submission and a protocol minimum of 20 ms; first four bins blocked if no submission observed, fifth remains open. Fixed modular candidates use the same policy in both domains. Equal run then family weighting. Exploratory paired family intervals, 20,000 draws, seed 31. No simultaneous optical/workload interventions.\n\nOverall MAE:\n'+s.query("stratum=='all'").to_string(index=False)+'\n\nAdmitted competing MAE:\n'+s.query("stratum=='admitted_competing'").to_string(index=False)+'\n\nShifted admitted-service paired comparisons:\n'+p.query("cohort=='validation_shift' and stratum=='admitted_competing' and candidate=='joint_transformer'").to_string(index=False)+'\n\nShifted total-service modular comparisons:\n'+p.query("cohort=='validation_shift' and target=='total' and stratum=='all' and candidate in ['a4_plus_joint_gate','rolling16_plus_joint_gate'] and reference in ['joint_transformer','rolling_5','joint_lead_gate']").to_string(index=False)+'\n\nGate audit:\n'+res['gate_audit'].to_string(index=False)+'\n'
        (tmp/'REPORT.md').write_bytes(report.encode());B.T.DS.json_write(tmp/'provenance.json',dict(**meta,training=False,output_sha256={p.name:B.T.DS.sha(p) for p in tmp.iterdir()}));
        if dest.exists():raise FileExistsError(dest)
        tmp.rename(dest);print(report);print('Saved:',dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['evaluate','verify']);a=p.parse_args();ad,ap,wd,wp,meta=audit(ROOT)
    if a.stage=='verify':
        q=B.R.verified(ROOT/OUT)
        if any(q.get(k)!=v for k,v in meta.items()) or q.get('training') is not False:raise ValueError('Review provenance mismatch')
        print('V16-B4 VERIFIED — DEVELOPMENT ONLY');return
    if (ROOT/OUT).exists():raise FileExistsError(ROOT/OUT)
    sc=B.T.DS.read(ROOT/B.T.SNAP/B.T.A.REF/'development/scaler.json');d=B.collect(ROOT,ad,ap,wd,wp,sc);_,_,val=B.splits(d)
    res=review(val,pd.read_csv(ROOT/B.OUT/'predictions.csv'))
    if audit(ROOT)[4]!=meta:raise ValueError('Upstream changed')
    save(ROOT,meta,res)

if __name__=='__main__':main()
