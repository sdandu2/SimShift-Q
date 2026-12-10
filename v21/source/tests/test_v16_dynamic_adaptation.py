import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_dynamic_adaptation as A
import numpy as np
import pandas as pd
import torch
import pytest


def data(cohort,family,n=12):
    rng=np.random.default_rng(31);x=rng.normal(size=(n,16,5)).astype('float32');s=np.ones((n,5,3),np.float32);s[::2,-1,0]=0
    y=rng.integers(1,5,(n,5)).astype('float32');y[::3]=0;y[::2,-1]=0
    i=pd.DataFrame(dict(cohort=cohort,family=family,run_id=[f'{family}-{j}' for j in range(n)],forecast_origin_bin=16,seed=31,case='sham',regime='pre'))
    return x,s,np.ones((n,16),np.float32),y,i,np.ones((n,4))


def joined(a,b):
    return tuple(pd.concat([x,y],ignore_index=True) if isinstance(x,pd.DataFrame) else np.concatenate([x,y]) for x,y in zip(a,b))


def test_disjoint_and_selection():
    a=data('train','a');v=joined(data('validation_in_range','b'),data('validation_shift','c'))
    assert len(A.check_splits(a,v)[0])==12
    with pytest.raises(ValueError):A.check_splits(a,joined(data('validation_in_range','a'),data('validation_shift','c')))


def test_loss_ignores_inactive():
    a=data('train','a');x,s,y=map(torch.from_numpy,(a[0],a[1],a[3]));m=A.CountForecastHead(A.SharedPatch(),2,3,True).eval();b=y.clone();b[::2,-1]=9999
    l,n=A.loss_for(m,'point',x,s,y,3);ll,nn=A.loss_for(m,'point',x,s,b,3);assert n==nn and torch.equal(l,ll)
    q=A.QuantilePatch(3).eval();l,n=A.loss_for(q,'quantile',x,s,y,3);ll,nn=A.loss_for(q,'quantile',x,s,b,3);assert n==nn and torch.equal(l,ll)
    r=A.JointHurdle(2,3).eval();l,n=A.loss_for(r,'risk',x,s,y,3);ll,nn=A.loss_for(r,'risk',x,s,b,3);assert n==nn and torch.equal(l,ll)


def test_fixture_fit_export(tmp_path):
    torch.set_num_threads(2)
    a=data('train','a');v=joined(data('validation_in_range','b'),data('validation_shift','c'))
    initial={'point':A.CountForecastHead(A.SharedPatch(),2,3,True).state_dict(),'quantile':A.QuantilePatch(3).state_dict(),'risk':A.JointHurdle(2,3).state_dict()}
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):result=A.adapt(a,v,dict(target_std=3,target_mean=2),initial,True)
    p,q,r=result[:3];assert len(p)==4 and len(q)==1 and len(r)==3
    assert all((x[v[1][...,0]==0]==0).all() for x in p.values());assert np.allclose(r['train_prevalence_risk'],1/3)
    A.validate_quantiles(q['dynamic_quantile_warm'],v[1]);assert all(((x>=0)&(x<=1)).all() for x in r.values())
    p['rolling_history_quantile']=np.ones_like(v[3])*v[1][...,0];q['rolling_history_quantile']=np.repeat(p['rolling_history_quantile'][...,None],3,axis=-1);r['history_risk']=r['train_prevalence_risk'].copy()
    led=A.T.ledgers(v[4],v[3],v[1],p,q,r);summary=A.T.summarize(*led);summary['risk_extra']=A.extra_risk(led[2]);A.save(tmp_path,{},True,led,summary,result)
    dest=tmp_path/Path(str(A.OUT)+'_smoke');m=A.DS.read(dest/'provenance.json');assert all(A.DS.sha(dest/n)==h for n,h in m['output_sha256'].items())
    with pytest.raises(FileExistsError):A.save(tmp_path,{},True,led,summary,result)


def test_reference_key_truth():
    old=pd.DataFrame(dict(model='old',run_id=['a','b'],actual=[1,2]));new=old.assign(model='new')
    assert len(A.merge_reference(old,new,['run_id'],['actual'],['old']))==4
    with pytest.raises(ValueError):A.merge_reference(old.assign(actual=9),new,['run_id'],['actual'],['old'])
    with pytest.raises(ValueError):A.merge_reference(old.assign(run_id='a'),new,['run_id'],['actual'],['old'])


def test_constant_risk_ap():
    v=data('validation_shift','c');_,_,r=A.T.ledgers(v[4],v[3],v[1],{'a':v[3]},{'q':np.repeat(v[3][...,None],3,axis=-1)},{'prior':np.full(len(v[0]),1/3)})
    m=A.extra_risk(r).iloc[0];assert m.average_precision==pytest.approx(1/3);assert m.sensitivity==0 and np.isnan(m.precision)


def test_paired_adaptation_gain():
    v=data('validation_shift','c');p,q,r=A.T.ledgers(v[4],v[3],v[1],{'patchtst_shared':v[3]+1,'dynamic_patch_scratch':v[3]+.5,'dynamic_patch_warm':v[3]},{'q':np.repeat(v[3][...,None],3,axis=-1)},{'risk':np.full(len(v[0]),1/3)})
    z=A.adaptation_pairs(p,q,r);w=z[(z.reference=='dynamic_patch_scratch')&(z.candidate=='dynamic_patch_warm')&(z.case=='all')&(z.regime=='all')];assert len(w)==1 and w.gain.iloc[0]==pytest.approx(.5)
