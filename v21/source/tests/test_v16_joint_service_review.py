import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import review_v16_joint_service as R
import numpy as np
import pandas as pd
import pytest


def fixture():
    n=4;x=np.zeros((n,16,6),np.float32);s=np.zeros((n,5,7),np.float32);s[:,:,0]=1;s[2:,:,3]=1;s[2:,:,5]=1
    y=np.zeros((n,5,2),np.float32);y[:,:,0]=3;y[1,-1,1]=2;y[2:,:,1]=2
    raw=np.zeros((n,16,2),np.float32);mask=np.ones_like(y,bool);actual=y[:,:,1]>0
    info=pd.DataFrame(dict(domain='workload',cohort='validation_shift',family=['f040','f040','f041','f041'],seed=31,case='light',run_id=['a','b','c','d'],forecast_origin_bin=16))
    d=(x,s,raw,y,mask,actual,info);pred={k:np.full_like(y,1.0) for k in R.MODELS};pred['joint_transformer'][:,:,0]=2
    p=R.B.summarize(d,pred,{'joint_transformer':np.zeros(n)})['predictions'];a=p.query("model=='joint_transformer' and target=='primary'").copy();a['model']='a4_primary_only';a['predicted']=3.;p=pd.concat([p,a],ignore_index=True)
    return d,p


def test_lead_gate_preserves_fifth_bin_and_submitted():
    d,_=fixture();g=R.lead_gate(d[1],d[4]);assert not g[:2,:4].any() and g[:2,4].all() and g[2:].all()


def test_known_rejection_remains_blocked():
    d,_=fixture();d[4][2,:,1]=False;g=R.lead_gate(d[1],d[4]);assert not g[2].any()


def test_gate_and_modular_predictions():
    d,p=fixture();_,raw=R.decode(d,p);out,g=R.compose(d,raw);np.testing.assert_array_equal(out['joint_lead_gate'][:,:,0],raw['joint_transformer'][:,:,0]);assert not out['joint_lead_gate'][:2,:4,1].any();assert out['joint_lead_gate'][1,4,1]==1;assert (out['a4_plus_joint_gate'][:,:,0]==3).all();assert (out['rolling16_plus_joint_gate'][:,:,0]==1).all()
    d[3][0,0,1]=1
    with pytest.raises(ValueError,match='lead-time'):R.compose(d,raw)


def test_alignment_and_total_integrity():
    d,p=fixture();R.decode(d,p.sample(frac=1,random_state=31));p.loc[p.index[0],'actual']=99
    with pytest.raises(ValueError,match='Truth'):R.decode(d,p)
    d,p=fixture();p.loc[(p.model=='joint_transformer')&(p.target=='total'),'predicted']=100
    with pytest.raises(ValueError,match='Aggregate'):R.decode(d,p)


def test_full_review_and_export(tmp_path):
    d,p=fixture();res=R.review(d,p);assert res['gate_audit'].blocked.sum()==8 and res['gate_audit'].blocked_positive.sum()==0;g=res['paired'].query("stratum=='all' and target=='competing' and candidate=='joint_lead_gate' and reference=='joint_transformer'");assert len(g)==1 and g.gain.iloc[0]>0
    R.save(tmp_path,dict(role=R.ROLE),res);assert R.B.R.verified(tmp_path/R.OUT)['training'] is False
    with pytest.raises(FileExistsError):R.save(tmp_path,{},res)
    (tmp_path/R.OUT/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):R.B.R.verified(tmp_path/R.OUT)
