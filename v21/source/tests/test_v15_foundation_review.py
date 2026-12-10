import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('v15_foundation_review',Path(__file__).resolve().parents[1]/'scripts/review_v15_foundations.py')
R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)

@pytest.fixture(scope='module')
def ledger():
    base=pd.DataFrame([(c,f'{c}_{f}_{r}',f,o,h,1.,float(h!=5)) for c in sorted(R.COHORTS) for f in range(8) for r in range(12) for o in range(24,46) for h in range(1,6)],columns=[*R.RUN,'seed','forecast_origin_bin','horizon_step','actual','scheduled_active'])
    base['actual']=base.scheduled_active
    p=pd.concat([base.assign(model=m,predicted=base.scheduled_active*(.5 if m==R.ROLL else .75)) for m in sorted(set(R.POINTS+R.INTERVALS+[R.ROLL]))],ignore_index=True)
    s=p.assign(mae=(p.actual-p.predicted).abs()).groupby(['model',*R.RUN,'seed'],as_index=False).mae.mean().assign(throughput_regime='functioning')
    q=p[p.model.isin(R.INTERVALS+[R.ROLL])].copy();q['q10']=0.;q['q50']=q.predicted;q['q90']=2*q.scheduled_active
    err=q.actual.to_numpy()[:,None]-q[['q10','q50','q90']].to_numpy();tau=np.array([.1,.5,.9]);q['pinball']=np.maximum(tau*err,(tau-1)*err).mean(1);q['interval_score']=q.q90-q.q10
    return p,s,q

def test_full_grid_pairing_and_intervals(ledger):
    p,s,q=ledger;sc,pairs=R.point_audit(p,s)
    assert len(pairs)==2*len(R.POINTS)
    assert np.allclose(pairs.gain,.2) and (pairs.wins==8).all()
    i=R.interval_audit(q,p,sc)
    assert len(i)==4*len(R.INTERVALS)
    assert np.allclose(i[i.metric=='interval_score'].gain,0)

def test_reject_alignment_and_corrupt_scores(ledger):
    p,s,_=ledger
    altered=p.copy();altered.loc[0,'actual']+=1
    with pytest.raises(ValueError,match='alignment'):R.point_audit(altered,s)
    altered=s.copy();altered.loc[0,'mae']+=1
    with pytest.raises(ValueError,match='MAE mismatch'):R.point_audit(p,altered)

def test_reject_quantile_crossing(ledger):
    p,s,q=ledger;sc,_=R.point_audit(p,s);q=q.copy();q.loc[q.index[0],'q10']=100
    with pytest.raises(ValueError,match='Invalid quantiles'):R.interval_audit(q,p,sc)

def test_hash_verification(tmp_path):
    p=tmp_path/'file';p.write_text('hello');h=R.sha(p);R.check_hashes(tmp_path,{'file':h});p.write_text('bad')
    with pytest.raises(ValueError,match='Checksum'):R.check_hashes(tmp_path,{'file':h})

def test_review_export_and_overwrite(tmp_path,ledger):
    import json
    p,s,q=ledger;root=tmp_path;src=root/R.C1;src.mkdir(parents=True);d=root/R.D4;d.mkdir(parents=True);(d/'provenance.json').write_text('{}');e=root/R.EX;e.mkdir(parents=True)
    np.savez_compressed(e/'history.npz',history=np.zeros((4224,16)))
    for name,df in [('predictions',p),('scores',s),('quantiles',q)]:df.to_csv(src/f'{name}.csv',index=False)
    models={}
    for name in ['chronos2','timesfm25']:
        meta=dict(input_sha256=R.sha(e/'history.npz'),smoke=False,forecast_seconds=10.,parameters=1,device='cpu',batch_size=32,revision='a'*40)
        raw=e/f'{name}.npz';np.savez_compressed(raw,quantiles=np.zeros((4224,5,3)),metadata=np.array(json.dumps(meta)))
        models[name]=dict(meta,output_sha256=R.sha(raw),raw_negative_fraction=0.,raw_crossing_fraction=0.)
    prov=dict(role='V15C1_DEVELOPMENT_ONLY',d4_sha256=R.sha(d/'provenance.json'),models=models,source_sha256={'results/benchmarks/v15_quantile_development/provenance.json':R.sha(d/'provenance.json')},output_sha256={f.name:R.sha(f) for f in src.iterdir()})
    (src/'provenance.json').write_text(json.dumps(prov));R.run(root)
    assert (root/R.OUT/'REPORT.md').exists();assert np.allclose(pd.read_csv(root/R.OUT/'foundation_resources.csv').windows_per_second,422.4)
    with pytest.raises(FileExistsError):R.run(root)
