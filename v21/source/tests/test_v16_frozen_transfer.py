from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_frozen_transfer as t
import numpy as np
import pandas as pd
import pytest


def trace():
    return pd.DataFrame(dict(bin_index=np.arange(1,51),new_delivered_pairs=np.arange(50)%7,r1_nonraw_fraction=.2,r2_nonraw_fraction=.3,r3_nonraw_fraction=.4))


def scale():
    return dict(input_columns=list(t.HISTORY),feature_mean=[1,.1,.1,.1,2],feature_std=[2,.2,.2,.2,3],fit_split='train')


def test_no_future_leakage_and_frozen_scale():
    a=trace();b=a.copy();b.loc[20:,'new_delivered_pairs']=99;b.loc[20:,'r1_nonraw_fraction']=.9
    x,s,r,y=t.inputs(a,scale(),[20]);xb,sb,rb,yb=t.inputs(b,scale(),[20]);np.testing.assert_array_equal(x,xb);np.testing.assert_array_equal(s,sb);np.testing.assert_array_equal(r,rb);assert not np.array_equal(y,yb)
    np.testing.assert_allclose(x[0,:,0],(a.new_delivered_pairs.iloc[4:20]-1)/2)
    np.testing.assert_allclose(x[0,0,4],(a.new_delivered_pairs.iloc[2:5].mean()-2)/3)


def test_origin_schedule_and_targets():
    x,s,r,y=t.inputs(trace(),scale(),t.ORIGINS);assert x.shape==(30,16,5) and y.shape==(30,5)
    np.testing.assert_array_equal(y[0],trace().new_delivered_pairs.iloc[16:21]);np.testing.assert_array_equal(s[-1,:,0],[1,0,0,0,0]);np.testing.assert_array_equal(r[-1],trace().new_delivered_pairs.iloc[29:45])


def test_phase_boundaries():
    assert t.regime(16,105,155)=='pre';assert t.regime(17,105,155)=='onset_boundary';assert t.regime(21,105,155)=='onset_boundary';assert t.regime(22,105,155)=='degraded';assert t.regime(27,105,155)=='recovery_boundary';assert t.regime(31,105,155)=='recovery_boundary';assert t.regime(32,105,155)=='recovered'
    assert all(t.regime(o,a,a+d) for a in (85,105,125) for d in (30,40,50) for o in t.ORIGINS)


def test_ledgers_and_eligible_risk():
    i=pd.DataFrame(dict(cohort=['v']*2,family=['a','b'],seed=[1,2],case=['sham','moderate_3db'],run_id=['a','b'],forecast_origin_bin=[16,45],regime=['pre','recovered']))
    y=np.array([[0,2,0,0,0],[0,0,0,0,0]],np.float32);s=np.zeros((2,5,3),np.float32);s[0,:2,0]=1;s[1,0,0]=1
    z=np.zeros_like(y);q=np.stack([z,z,z+2*s[...,0]],-1);p=np.array([.2,.7]);point,quant,r=t.ledgers(i,y,s,{'x':z},{'x':q},{'x':p})
    assert len(point)==10 and len(quant)==10 and r.eligible.tolist()==[True,False] and r.zero.tolist()==[0,1]
    assert quant.interval_score.iloc[1]==2;assert r.brier.iloc[0]==pytest.approx(.04)


def test_family_weights_and_pairing():
    rows=[]
    for f,n in [('a',2),('b',10)]:
        for j in range(n):
            for m,e in [('ref',3),('new',1 if f=='a' else 4)]:rows.append(dict(cohort='v',family=f,run_id=f+str(j),case='moderate_3db',regime='degraded',model=m,ae=e))
    a,b=t.family_summary(pd.DataFrame(rows),['ae'],'ref');r=b.query("case=='all' and regime=='all'").iloc[0];assert r.gain==pytest.approx(.5);assert r.families==2 and r.wins==1
    with pytest.raises(ValueError,match='Unpaired'):t.family_summary(pd.DataFrame(rows[:-1]),['ae'],'ref')


def test_output_no_overwrite(tmp_path):
    (tmp_path/t.OUT).mkdir(parents=True)
    with pytest.raises(FileExistsError):t.save(tmp_path,{},None,None,None,{}, {})


def test_report_and_integrity_export(tmp_path):
    # Two cohorts and two complete families each, all severity cases, with actual shapes.
    info=[];raw=[];sched=[];truth=[]
    for c in ('validation_in_range','validation_shift'):
        for f in range(2):
            for case in t.DS.CASES:
                run=f'{c}_{f}_{case}';x,s,r,y=t.inputs(trace(),scale(),t.ORIGINS)
                raw.append(r);sched.append(s);truth.append(y)
                info.extend(dict(cohort=c,family=f'{c}_{f}',seed=f,case=case,run_id=run,forecast_origin_bin=int(o),regime=t.regime(o,105,155)) for o in t.ORIGINS)
    i=pd.DataFrame(info);s=np.concatenate(sched);y=np.concatenate(truth);raw=np.concatenate(raw);q=t.F.rolling(raw,s);z=q[...,1]
    p={n:z for n in t.POINTS};qs={n:q for n in ('rolling_history_quantile','patchtst_quantile')};risk={n:np.full(len(i),.2,np.float32) for n in t.RISKS}
    point,ql,r=t.ledgers(i,y,s,p,qs,risk);summary=t.summarize(point,ql,r)
    assert len(point)==len(i)*5*len(t.POINTS);assert set(summary['point_summary'].model)==set(t.POINTS)
    assert (summary['point_paired'].gain==0).all();assert (summary['risk_paired'].gain==0).all()
    t.save(tmp_path,{'role':t.ROLE},point,ql,r,summary,{'direct':0.})
    d=tmp_path/t.OUT;p=t.DS.read(d/'provenance.json');assert p['windows']==len(i)
    assert all(t.DS.sha(d/k)==v for k,v in p['output_sha256'].items())
