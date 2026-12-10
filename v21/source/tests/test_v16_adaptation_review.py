import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import review_v16_adaptation as R

def test_tied_threshold_budget():
    z=[1,0,1,0,0];p=[.9,.9,.8,.1,.1]
    assert R.select_threshold(z,p,0)>1
    t=R.select_threshold(z,p,.34)
    assert t==.8 and R.rates(z,p,t)['tp']==2

def test_shift_does_not_choose_threshold():
    rows=[]
    for m in R.RISKS:
        for c in ['validation_in_range','validation_shift']:
            for i,(z,p) in enumerate(zip([1,0,0,0],[.8,.1,.2,.3])):rows.append(dict(model=m,cohort=c,eligible=True,zero=z,probability=p))
    x=pd.DataFrame(rows);a=R.alerts(x);x.loc[x.cohort=='validation_shift','probability']=.99;b=R.alerts(x)
    assert a.threshold.equals(b.threshold)

def test_family_weight_and_gain():
    rows=[]
    for f,run,rep in [('a','r1',100),('b','r2',1)]:
        for m,v in [('ref',3 if f=='a' else 1),('cand',1)]:
            rows.extend([dict(cohort='v',family=f,run_id=run,model=m,ae=v)]*rep)
    a=R.pair(pd.DataFrame(rows),'ae','ref','cand')[0]
    assert a['gain']==1 and a['families']==2 and a['wins']==1

def test_alignment_rejects_truth_change():
    a=pd.DataFrame(dict(model=['a','b'],k=[1,1],y=[0,1]))
    with pytest.raises(ValueError):R.aligned(a,['a','b'],['k'],['y'])

def test_verified_rejects_corruption(tmp_path):
    import json
    p=tmp_path/'data';p.write_text('original');(tmp_path/'provenance.json').write_text(json.dumps({'output_sha256':{'data':R.sha(p)}}))
    R.verified(tmp_path);p.write_text('changed')
    with pytest.raises(ValueError):R.verified(tmp_path)

def test_review_fixture():
    points=[];quant=[];risk=[]
    for c in ['validation_in_range','validation_shift']:
        for family in ['a','b']:
            for case in ['sham','fault']:
                for o in [16,17]:
                    base=dict(cohort=c,family=family,run_id=c+family+case,forecast_origin_bin=o,case=case,seed=1,regime='pre')
                    z=o==16
                    for m in R.RISKS:risk.append(dict(**base,model=m,zero=z,eligible=True,probability=.8 if z else .1))
                    for k in range(1,6):
                        b=dict(**base,horizon_step=k,actual=0 if z else 1,scheduled_active=1)
                        for m in R.MODELS:points.append(dict(**b,model=m,predicted=b['actual'] if m==R.MODELS[0] else 1))
                        for m in ['dynamic_quantile_warm','rolling_history_quantile','patchtst_quantile']:quant.append(dict(**b,model=m,q10=0,q50=1,q90=2))
    p,q,r=map(pd.DataFrame,(points,quant,risk));a,b=R.review(p,q,r)
    assert len(a)==40 and len(b)==12
    assert (a[a.metric=='ae'].gain==.5).all()
    assert (b.sensitivity==1).all()
