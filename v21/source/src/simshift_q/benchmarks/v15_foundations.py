"""V15-C1: target-history-only zero-shot comparison, development only."""
from __future__ import annotations
import json,runpy,shutil,tempfile,re
from pathlib import Path
import numpy as np
import pandas as pd
from simshift_q.benchmarks import v15_quantiles as Q
B=Q.B;H=Q.H
OUT=Path('results/benchmarks/v15_foundation_development')
EXCHANGE=Path('results/benchmarks/v15_foundation_exchange')
MODELS={'chronos2':('amazon/chronos-2','2.2.2'),'timesfm25':('google/timesfm-2.5-200m-pytorch','2.0.2')}
SOURCES=(*Q.SOURCES,'src/simshift_q/benchmarks/v15_foundations.py','scripts/run_v15_foundations.py','scripts/v15_foundation_worker.py')

def history(data):
    i=data.scaler['input_columns'].index('new_delivered_pairs')
    raw=data.arrays['validation']['X'][:,-16:,i]*float(data.scaler['feature_std'][i])+float(data.scaler['feature_mean'][i]);r=np.rint(raw)
    if r.shape!=(len(data.indexes['validation']),16) or not np.isfinite(raw).all() or (r<0).any() or not np.allclose(raw,r,atol=2e-5,rtol=0):raise AssertionError('Invalid delivery history')
    return r.astype(np.float32)

def gate(q,s):
    q=np.asarray(q,dtype=np.float32)
    if q.shape!=(*s.shape[:2],3) or not np.isfinite(q).all():raise AssertionError('Invalid raw quantiles')
    q=np.sort(q.clip(min=0),axis=-1)*(s[...,0:1]>.5);Q.validate_quantiles(q,s);return q

def aligned_q(data,ledger,name):
    ix=data.indexes['validation'];order=pd.MultiIndex.from_arrays([np.repeat(ix.run_id.to_numpy(),5),np.repeat(ix.forecast_origin_bin.to_numpy(),5),np.tile(np.arange(1,6),len(ix))],names=B.KEYS)
    p=ledger[ledger.model==name].set_index(B.KEYS)
    if p.index.has_duplicates or len(p)!=len(order) or not p.index.difference(order).empty or not order.difference(p.index).empty:raise AssertionError('D4 quantile keys differ')
    p=p.reindex(order);s=data.future['validation'];y=Q.target(data,'validation')
    mapping=data.manifests['validation'].set_index('run_id').cohort
    if not np.array_equal(p.cohort,np.repeat(ix.run_id.map(mapping).to_numpy(),5)) or not np.array_equal(p.scheduled_active,s[...,0].ravel()) or not np.array_equal(p.actual,y.ravel()):raise AssertionError('D4 quantile target/schedule mismatch')
    q=p[['q10','q50','q90']].to_numpy(np.float32).reshape(-1,5,3);Q.validate_quantiles(q,s);return q

def load(root):
    data,refs=Q.load(root);d=root/Q.OUT;p=json.loads((d/'provenance.json').read_text(encoding='utf-8'))
    if p['role']!='V15D4_DEVELOPMENT_ONLY' or p['quick_smoke'] is not False or p['seed']!=31 or p['taus']!=list(Q.TAUS) or set(p['source_sha256'])!=set(Q.SOURCES) or p['d3_provenance_sha256']!=B.hash_file(root/Q.C.OUT/'provenance.json'):raise AssertionError('Expected full D4 provenance')
    api=runpy.run_path(str(root/'scripts/freeze_v14_reference.py'));api['check_hashes'](root,p['source_sha256']);api['check_hashes'](d,p['output_sha256'])
    ledger=pd.read_csv(d/'quantiles.csv');qs={n:aligned_q(data,ledger,n) for n in (Q.MODEL,Q.EMPIRICAL)}
    point=pd.read_csv(d/'predictions.csv');part=point[point.model.isin(H.REFERENCES)&(point.model!=H.BASE)]
    for n,q in qs.items():
        v=H.align_forecasts(data,{},pd.concat([part,point[point.model==n].assign(model=H.BASE)],ignore_index=True))[H.BASE]
        if not np.array_equal(v,q[...,1]):raise AssertionError('D4 median differs')
    return data,refs,qs

def export(root,data):
    dest=root/EXCHANGE;dest.mkdir(parents=True,exist_ok=True);path=dest/'history.npz';manifest=dest/'input_manifest.json';x=history(data)
    if path.exists() or manifest.exists():raise FileExistsError('Existing foundation input bundle')
    with path.open('xb') as f:np.savez_compressed(f,history=x)
    meta=dict(role='V15C1_DEVELOPMENT_ONLY',input_sha256=B.hash_file(path),d4_sha256=B.hash_file(root/Q.OUT/'provenance.json'),rows=len(x),source_sha256={n:B.hash_file(root/n) for n in SOURCES})
    with manifest.open('x',encoding='utf-8') as f:json.dump(meta,f,indent=2,sort_keys=True)
    return path

def read_outputs(root,data):
    dest=root/EXCHANGE;path=dest/'history.npz';meta=json.loads((dest/'input_manifest.json').read_text());x=history(data)
    if meta['input_sha256']!=B.hash_file(path) or meta['d4_sha256']!=B.hash_file(root/Q.OUT/'provenance.json') or meta['source_sha256']!={n:B.hash_file(root/n) for n in SOURCES}:raise AssertionError('Export provenance changed')
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!={'history'} or not np.array_equal(f['history'],x):raise AssertionError('Input history differs')
    out={};records={};s=data.future['validation']
    for n,(repo,pkg) in MODELS.items():
        file=dest/f'{n}.npz'
        with np.load(file,allow_pickle=False) as f:q=f['quantiles'];m=json.loads(f['metadata'].item())
        if m['model']!=n or m['repo']!=repo or m['package_version']!=pkg or m['smoke'] is not False or m['input_sha256']!=meta['input_sha256'] or m['worker_sha256']!=B.hash_file(root/'scripts/v15_foundation_worker.py') or not re.fullmatch('[0-9a-f]{40}',m['revision']) or not m['weights_sha256']:raise AssertionError('Foundation provenance mismatch')
        records[n]=dict(m,output_sha256=B.hash_file(file),raw_negative_fraction=float((q<0).mean()),raw_crossing_fraction=float((np.diff(q,axis=-1)<0).any(-1).mean()))
        out[n]=gate(q,s)
    return out,records

def rolling(x,s):
    # Window-local empirical quantiles of the 16 observed counts, repeated across horizons.
    q=np.quantile(x,Q.TAUS,axis=1,method='inverted_cdf').T
    return gate(np.repeat(q[:,None,:],5,axis=1),s)

def evaluate(data,refs,qs,new):
    s=data.future['validation'];x=history(data);allq=dict(qs,**new,rolling_history_quantile=rolling(x,s));pred=dict(refs,**{n:q[...,1] for n,q in allq.items()});pred['last_value']=np.repeat(x[:,-1:],5,axis=1)*(s[...,0]>.5)
    scores,cohort,ledger,horizon=B.score_development(data,pred);B._validate_run_alignment(scores,set(pred));interval=Q.interval_ledger(data,allq);active=interval[interval.scheduled_active>.5];family=active.groupby(['cohort','model','seed'],as_index=False)[Q.METRICS].mean();pool=active.groupby(['cohort','model'],as_index=False)[Q.METRICS].mean();pairs=[]
    for c,g in family.groupby('cohort'):
        for metric in ('pinball','interval_score'):
            w=g.pivot(index='seed',columns='model',values=metric)
            if w.isna().any().any():raise AssertionError('Unpaired families')
            for ref in (Q.MODEL,'rolling_history_quantile',Q.EMPIRICAL):
                for n in new:
                    v=(w[ref]-w[n]).to_numpy();rng=np.random.default_rng(31);d=v[rng.integers(0,len(v),(2000,len(v)))].mean(1);pairs.append(dict(cohort=c,metric=metric,reference=ref,candidate=n,gain=v.mean(),ci_lower_95=np.quantile(d,.025),ci_upper_95=np.quantile(d,.975),family_win_fraction=(v>0).mean(),families=len(v)))
    paired=pd.concat([B.paired_family_gains(scores,base=r,comparison=n,n_boot=2000,seed=31) for r in (Q.MODEL,'rolling_history_quantile','last_value','patchtst_external_hurdle','patchtst_shared','tcn') if r in pred for n in new],ignore_index=True)
    return dict(scores=scores,cohort=cohort,predictions=ledger,horizon_mae=horizon,paired_gains=paired,quantiles=interval,interval_metrics=pool,interval_family=family,interval_paired=pd.DataFrame(pairs))

def save(root,result,records):
    dest=root/OUT
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.v15c1_',dir=dest.parent))
    try:
        for n,df in result.items():df.to_csv(stage/f'{n}.csv',index=False,lineterminator='\n')
        text='# V15-C1 foundation models — DEVELOPMENT ONLY\n\nChronos-2 and TimesFM-2.5 zero-shot, independent windows, 16 raw count bins, 5 future bins. Known schedule used only for postprocessing gate; negative outputs clipped and crossing quantiles sorted, raw violation rates retained. Local multivariate models have richer inputs and supervised training: not matched-information superiority claims. Rolling empirical and last-value baselines use the same input tier. All comparisons exploratory; no new test data. Runtime includes batching, not controlled end-to-end latency.\n\n'+result['cohort'].to_string(index=False)+'\n\n'+result['interval_metrics'].to_string(index=False)+'\n'
        (stage/'REPORT.md').write_text(text,encoding='utf-8');p=dict(role='V15C1_DEVELOPMENT_ONLY',models=records,d4_sha256=B.hash_file(root/Q.OUT/'provenance.json'),source_sha256={n:B.hash_file(root/n) for n in SOURCES},output_sha256={f.name:B.hash_file(f) for f in stage.iterdir()});(stage/'provenance.json').write_text(json.dumps(p,indent=2,sort_keys=True),encoding='utf-8')
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return dest
