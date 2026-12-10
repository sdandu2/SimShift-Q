import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_history_budget as C
import numpy as np
import pandas as pd
import pytest
import torch


def trace():
    t=pd.DataFrame(dict(bin_index=np.arange(1,51),new_delivered_pairs=np.r_[np.zeros(4),np.arange(1,43),np.zeros(4)],r1_nonraw_fraction=np.zeros(50),r2_nonraw_fraction=np.ones(50)*.2,r3_nonraw_fraction=np.ones(50)*.4))
    sc=dict(input_columns=list(C.T.HISTORY),feature_mean=[0.]*5,feature_std=[1.]*5,fit_split='train')
    return t,sc


def test_exact_history_and_no_future_observation():
    t,s=trace();o=np.array([4,8,16]);a=C.windows(t,s,o,20,230);t.loc[16:,'r1_nonraw_fraction']=.9;t.loc[16:45,'new_delivered_pairs']=99;b=C.windows(t,s,o,20,230)
    assert all(np.array_equal(a[k],b[k]) for k in (0,1,2)) and not np.array_equal(a[3],b[3])
    info=pd.DataFrame(dict(origin=o));d=(*a,info);v=C.subset(d,[False,True,True],8);assert v[0].shape==(2,8,4);assert np.array_equal(v[2][0],t.new_delivered_pairs.to_numpy()[:8]);assert np.array_equal(v[2][1],t.new_delivered_pairs.to_numpy()[8:16])
    with pytest.raises(ValueError):C.subset(d,[True,False,False],8)


def test_no_hidden_rolling_history():
    t,s=trace();o=np.array([16]);a=C.windows(t,s,o,20,230);t.loc[4:11,'new_delivered_pairs']=99;b=C.windows(t,s,o,20,230)
    da=C.subset((*a,pd.DataFrame(dict(origin=o))),[True],4);db=C.subset((*b,pd.DataFrame(dict(origin=o))),[True],4)
    assert all(np.array_equal(da[k],db[k]) for k in range(4))


def fixture(cohort,family,h,origin=16):
    n=8;rng=np.random.default_rng(31);x=rng.normal(size=(n,h,4)).astype('f');s=np.zeros((n,5,3),'f');s[:,:4,0]=1;s[0,4,0]=1;r=np.ones((n,h),'f');y=np.ones((n,5),'f');y[:,4]=0;y[0,4]=1
    i=pd.DataFrame(dict(domain='optical',cohort=cohort,family=family,seed=31,case='sham',run_id=[f'{family}_{k}' for k in range(n)],origin=origin,band='80_225ms' if origin>=16 else '20_35ms' if origin<8 else '40_75ms'))
    return x,s,r,y,i


def test_same_parameters_masking_and_training_leakage():
    torch.set_num_threads(1);m=C.HistoryTransformer(2.)
    for h in C.HISTORIES:
        d=fixture('train','f000',h);p=C.predict(m,d);assert p.shape==(8,5) and np.all(p[1:,-1]==0)
    with pytest.raises(ValueError):C.fit(fixture('train','f000',4),fixture('validation_in_range','f000',4),2.,True)
    with pytest.raises(ValueError):C.fit(fixture('train','f000',4,4),fixture('validation_in_range','f032',4),2.,True)


def test_training_export_and_no_unmatched_history_comparison(tmp_path):
    torch.set_num_threads(1);models={};trees={};curves=[];best={};led=[]
    for h in C.HISTORIES:
        tr=fixture('train','f000',h);va=fixture('validation_in_range','f032',h);m,c,b=C.fit(tr,va,2.,True);p,tm=C.tree(tr,va,True);pred={**C.baselines(tr,va),'transformer':C.predict(m,va),'histgb':p};led.append(C.ledger(va,pred,h));models[h]=m;trees[h]=tm;curves.append(c.assign(history_bins=h));best[h]=b
        if h==4:
            early=fixture('validation_in_range','f032',h,4);led.append(C.ledger(early,{**C.baselines(tr,early),'transformer':C.predict(m,early),'histgb':C.tree(tr,early,True)[0]},h))
    full=pd.concat(led,ignore_index=True);res=C.summarize(full);q=res['paired'].query("comparison=='history_length'");assert len(q)==4 and set(q.band)=={'80_225ms'}
    C.save(tmp_path,dict(role=C.ROLE),True,full,res,curves,models,trees,2.,best);dest=tmp_path/Path(str(C.OUT)+'_smoke');assert C.B.R.verified(dest)['smoke']
    with pytest.raises(FileExistsError):C.save(tmp_path,dict(role=C.ROLE),True,full,res,curves,models,trees,2.,best)
    (dest/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):C.B.R.verified(dest)


def test_schedule_gate_rejects_inconsistent_truth():
    t,s=trace();t.loc[46,'new_delivered_pairs']=1
    with pytest.raises(ValueError):C.windows(t,s,np.array([45]),20,230)
