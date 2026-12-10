"""V15-E1: ledger-only paired audit and recorded foundation resource inventory."""
from __future__ import annotations
import argparse, hashlib, json, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

C1=Path('results/benchmarks/v15_foundation_development')
D4=Path('results/benchmarks/v15_quantile_development')
EX=Path('results/benchmarks/v15_foundation_exchange')
OUT=Path('results/benchmarks/v15_foundation_review')
KEY=['cohort','run_id','forecast_origin_bin','horizon_step']
RUN=['cohort','run_id']
COHORTS={'validation_in_range','validation_shift'}
POINTS=['patchtst_external_hurdle','patchtst_shared','patchtst_quantile','chronos2','timesfm25','tcn','hurdle_history','histgb_history_16','last_value']
INTERVALS=['patchtst_quantile','chronos2','timesfm25','train_empirical_quantile']
ROLL='rolling_history_quantile'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check_hashes(root,ledger):
    for rel,h in ledger.items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p)!=h:raise ValueError(f'Checksum mismatch: {rel}')

def paired(frame,metric,reference,candidate,n_boot=20000):
    rows=[]
    for cohort,g in frame.groupby('cohort'):
        w=g[g.model.isin([reference,candidate])].pivot(index='seed',columns='model',values=metric)
        if set(w.columns)!={reference,candidate} or w.isna().any().any() or not len(w):raise ValueError('Unpaired family results')
        v=(w[reference]-w[candidate]).to_numpy(float)
        rng=np.random.default_rng(31);boot=v[rng.integers(0,len(v),(n_boot,len(v)))].mean(1)
        rows.append(dict(cohort=cohort,metric=metric,reference=reference,candidate=candidate,gain=v.mean(),ci_lower_95=np.quantile(boot,.025),ci_upper_95=np.quantile(boot,.975),families=len(v),wins=int((v>0).sum()),bootstrap_resamples=n_boot))
    return rows

def point_audit(pred,scores):
    if pred.duplicated(['model',*KEY]).any() or scores.duplicated(['model',*RUN]).any():raise ValueError('Duplicate prediction/run keys')
    if set(pred.model)!=set(scores.model) or not set(POINTS+[ROLL]).issubset(pred.model):raise ValueError('Missing forecast model')
    if set(pred.cohort)!=COHORTS:raise ValueError('Unexpected cohorts')
    if not np.isfinite(pred[['actual','predicted','scheduled_active']]).all().all() or (pred.predicted<0).any() or not pred.scheduled_active.isin([0,1]).all() or (pred.loc[pred.scheduled_active==0,'predicted']!=0).any():raise ValueError('Invalid physical forecast')
    base=pred[pred.model==ROLL].set_index(KEY).sort_index()
    if set(base.index.get_level_values('forecast_origin_bin'))!=set(range(24,46)) or set(base.index.get_level_values('horizon_step'))!=set(range(1,6)) or not (base.groupby(level=RUN).size()==110).all():raise ValueError('Forecast grid differs')
    for _,g in pred.groupby('model'):
        g=g.set_index(KEY).sort_index()
        if not g.index.equals(base.index) or not np.array_equal(g[['actual','scheduled_active']],base[['actual','scheduled_active']]):raise ValueError('Forecast alignment differs')
    calc=pred.assign(mae_rebuilt=(pred.actual-pred.predicted).abs()).groupby(['model',*RUN],as_index=False).mae_rebuilt.mean()
    s=scores.merge(calc,on=['model',*RUN],how='outer',validate='one_to_one',indicator=True)
    if not (s._merge=='both').all() or not np.allclose(s.mae,s.mae_rebuilt,atol=2e-5,rtol=0):raise ValueError('Run MAE mismatch')
    r=s[s.model==ROLL]
    if not (r.groupby('cohort').size()==96).all() or not (r.groupby(['cohort','seed']).size()==12).all() or not (r.groupby('cohort').seed.nunique()==8).all():raise ValueError('Expected eight families x twelve runs in each cohort')
    mapping=r.set_index(RUN)[['seed','throughput_regime']].sort_index()
    for _,g in s.groupby('model'):
        if not g.set_index(RUN)[['seed','throughput_regime']].sort_index().equals(mapping):raise ValueError('Family/run metadata differs')
    family=s.groupby(['cohort','model','seed'],as_index=False).mae.mean()
    return s, pd.DataFrame([p for n in POINTS for p in paired(family,'mae',ROLL,n)])

def interval_audit(q,pred,s):
    if q.duplicated(['model',*KEY]).any() or set(q.model)!=set(INTERVALS+[ROLL]):raise ValueError('Invalid quantile ledger')
    values=q[['q10','q50','q90']].to_numpy(float)
    if not np.isfinite(values).all() or (values<0).any() or (np.diff(values,axis=1)<0).any() or (values[q.scheduled_active==0]!=0).any():raise ValueError('Invalid quantiles')
    p=pred[pred.model.isin(q.model.unique())][['model',*KEY,'actual','scheduled_active','predicted']]
    a=q.merge(p,on=['model',*KEY],how='outer',suffixes=('','_point'),indicator=True,validate='one_to_one')
    if not (a._merge=='both').all() or not np.array_equal(a.scheduled_active,a.scheduled_active_point) or not np.allclose(a.actual,a.actual_point,atol=2e-5,rtol=0) or not np.allclose(a.q50,a.predicted,atol=2e-5,rtol=0):raise ValueError('Quantile/point alignment differs')
    a=a.drop(columns='_merge').merge(s[s.model==ROLL][[*RUN,'seed']],on=RUN,suffixes=('','_run'),validate='many_to_one')
    if not np.array_equal(a.seed,a.seed_run):raise ValueError('Quantile family differs')
    err=a.actual.to_numpy()[:,None]-a[['q10','q50','q90']].to_numpy()
    tau=np.array([.1,.5,.9]);a['pinball_rebuilt']=np.maximum(tau*err,(tau-1)*err).mean(1)
    a['interval_score_rebuilt']=a.q90-a.q10+10*(a.q10-a.actual).clip(lower=0)+10*(a.actual-a.q90).clip(lower=0)
    for m in ['pinball','interval_score']:
        if not np.allclose(a[m],a[m+'_rebuilt'],atol=2e-5,rtol=0):raise ValueError(f'{m} reconstruction differs')
    a=a[a.scheduled_active==1];family=a.groupby(['cohort','model','seed'],as_index=False)[['pinball','interval_score']].mean()
    return pd.DataFrame([p for metric in ['pinball','interval_score'] for n in INTERVALS for p in paired(family,metric,ROLL,n)])

def run(root):
    root=root.resolve();src=root/C1;dest=root/OUT
    if dest.exists():raise FileExistsError(dest)
    prov=json.loads((src/'provenance.json').read_text(encoding='utf-8'))
    if prov['role']!='V15C1_DEVELOPMENT_ONLY' or prov['d4_sha256']!=sha(root/D4/'provenance.json'):raise ValueError('C1 upstream differs')
    check_hashes(root,prov['source_sha256']);check_hashes(src,prov['output_sha256'])
    pred=pd.read_csv(src/'predictions.csv');scores=pd.read_csv(src/'scores.csv');s,p=point_audit(pred,scores);i=interval_audit(pd.read_csv(src/'quantiles.csv'),pred,s)
    resource=[]
    for name in ('chronos2','timesfm25'):
        m=prov['models'][name];raw=root/EX/f'{name}.npz'
        if sha(raw)!=m['output_sha256'] or m['input_sha256']!=sha(root/EX/'history.npz') or m['smoke'] is not False:raise ValueError('Raw foundation provenance differs')
        with np.load(raw,allow_pickle=False) as z:
            if z['quantiles'].shape!=(4224,5,3):raise ValueError('Unexpected raw forecast size')
            if json.loads(z['metadata'].item())!= {k:v for k,v in m.items() if k not in ('output_sha256','raw_negative_fraction','raw_crossing_fraction')}:raise ValueError('Raw metadata differs')
        sec=float(m['forecast_seconds']);
        if not np.isfinite(sec) or sec<=0:raise ValueError('Invalid duration')
        resource.append(dict(model=name,parameters=m['parameters'],device=m['device'],batch_size=m['batch_size'],forecast_seconds=sec,windows_per_second=4224/sec,revision=m['revision'],raw_negative_fraction=m['raw_negative_fraction'],raw_crossing_fraction=m['raw_crossing_fraction']))
    resources=pd.DataFrame(resource);stage=Path(tempfile.mkdtemp(prefix='.v15e1_',dir=dest.parent))
    try:
        for name,df in [('point_vs_rolling',p),('interval_vs_rolling',i),('foundation_resources',resources)]:df.to_csv(stage/f'{name}.csv',index=False,lineterminator='\n')
        report='# V15-E1 — development-only foundation review\n\nPositive gain favors candidate vs rolling history. Family bootstrap (20,000 draws, seed 31), exploratory, unadjusted; no new simulations or fitting. Foundation duration is previously recorded batched inference, not controlled latency or end-to-end runtime.\n\n'+p.to_string(index=False)+'\n\n'+i.to_string(index=False)+'\n\n'+resources.to_string(index=False)+'\n'
        (stage/'REPORT.md').write_text(report,encoding='utf-8')
        (stage/'provenance.json').write_text(json.dumps(dict(role='V15E1_DEVELOPMENT_ONLY',c1_sha256=sha(src/'provenance.json'),review_script_sha256=sha(Path(__file__)),output_sha256={f.name:sha(f) for f in stage.iterdir()}),indent=2),encoding='utf-8')
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest)
    finally:
        if stage.exists():shutil.rmtree(stage)
    print(report);print('Saved:',dest)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);run(parser.parse_args().root)
