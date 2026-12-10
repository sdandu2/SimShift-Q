import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_joint_service as B
import numpy as np
import pandas as pd
import torch
import pytest


def meta(status='approved'):
    ms=B.T.DS.PS_PER_MS
    return dict(workload=dict(memories=4,submit_ms=85,start_ms=105,end_ms=155),competing_status=status,competing_events=[dict(kind='submit',time_ps=85*ms),dict(kind=status,time_ps=int(85.4*ms))])


def test_causal_approval_and_exact_boundary():
    origins=np.array([16,17,18,21,31]);s,g,a=B.request_features(origins,meta(),1.)
    assert not s[:2].any() and g[:2].all()
    assert s[2,:,0].all() and s[2,:,1].all()
    assert np.array_equal(s[2,:,2], [0,0,0,1,1]);assert g[3].all() and not g[4].any()


def test_rejection_not_known_in_advance():
    o=np.array([16,17,18]);s,g,a=B.request_features(o,meta('rejected'),1.)
    assert not s[:2].any() and g[:2].all() and not g[2].any() and not a.any()
    m=meta();m['workload']['start_ms']=125;m['workload']['end_ms']=175
    z,h,_=B.request_features(o[:2],m,1.);assert np.array_equal(z,s[:2]) and np.array_equal(h,g[:2])


def test_no_synthetic_sham_signal():
    m=meta();m['workload']['memories']=0;m['competing_status']='sham';m['competing_events']=m['competing_events'][:1]
    s,g,a=B.request_features(np.arange(16,46),m,1.);z,h,b=B.request_features(np.arange(16,46),{},1.);assert np.array_equal(s,z) and np.array_equal(g,h) and np.array_equal(a,b)


def fixture(cohort,family):
    n=16;rng=np.random.default_rng(31);x=rng.normal(size=(n,16,6)).astype('f');s=np.zeros((n,5,7),np.float32);s[:,:,0]=1;s[:,:,5]=1;s[:,:,6]=.5;raw=np.ones((n,16,2),np.float32);y=np.ones((n,5,2),np.float32);y[:4,:,0]=0;mask=np.ones_like(y,bool);mask[4:8,:,1]=False;y[~mask]=0;actual=mask[:,:,1].copy();s[:,:,5]=actual;info=pd.DataFrame(dict(domain='workload',cohort=cohort,family=family,seed=31,case='light',run_id=[f'{family}_{i}' for i in range(n)],forecast_origin_bin=16));return x,s,raw,y,mask,actual,info


def test_training_tree_summary_and_export(tmp_path):
    torch.set_num_threads(1);tr=fixture('train','f000');va=fixture('validation_in_range','f032');m,c,be=B.fit(tr,va,2.,True);p,r=B.predict(m,va);tp,rr,models,rm,prior=B.trees(tr,va,True);pred={**B.baselines(va,tr),'joint_transformer':p,'joint_histgb':tp};res=B.summarize(va,pred,dict(joint_transformer=r,joint_tree=rr,train_prevalence=np.full(len(r),prior)));assert np.isfinite(p).all() and not p[~va[4]].any();assert len(res['paired'])>0;res['a4_primary_comparison']=pd.DataFrame({'ae':[1.]});B.save(tmp_path,dict(role=B.ROLE),True,res,m,c,be,models,rm,prior,2.);folder=tmp_path/Path(str(B.OUT)+'_smoke');assert B.R.verified(folder)['smoke'];(folder/'REPORT.md').write_text('corrupt');
    with pytest.raises(ValueError):B.R.verified(folder)


def test_training_split_rejected():
    with pytest.raises(ValueError):B.fit(fixture('train','f000'),fixture('validation_in_range','f000'),2.,True)


def test_windows_future_counts_do_not_enter_inputs():
    t=pd.DataFrame(dict(bin_index=np.arange(1,51),new_delivered_pairs=np.ones(50),r1_nonraw_fraction=np.zeros(50),r2_nonraw_fraction=np.zeros(50),r3_nonraw_fraction=np.zeros(50),competing_new_pairs=np.zeros(50)))
    sc=dict(input_columns=list(B.T.HISTORY),feature_mean=[0.]*5,feature_std=[1.]*5,target_std=2.,fit_split='train')
    m=meta();m['config']=dict(simulation=dict(request_start_ms=20,request_end_ms=230));orig=np.array([16]);a=B.windows(t,m,sc,orig)
    t.loc[16:,'new_delivered_pairs']=99;t.loc[16:,'competing_new_pairs']=20;m['workload']['start_ms']=125;m['workload']['end_ms']=175;b=B.windows(t,m,sc,orig)
    for k in (0,1,2,4):assert np.array_equal(a[k],b[k])
    assert not np.array_equal(a[3],b[3])


def test_a4_replay_alignment():
    a=pd.DataFrame(dict(domain=['optical','workload'],run_id=['a','b'],forecast_origin_bin=[16,16],horizon_step=[1,1],actual=[1,2],predicted=[1.2,2.2]));b=a.iloc[:1].copy().assign(model='dynamic_patch_warm');assert B.check_a4_replay(a,b)==0
    b['predicted']=2.
    with pytest.raises(ValueError):B.check_a4_replay(a,b)
