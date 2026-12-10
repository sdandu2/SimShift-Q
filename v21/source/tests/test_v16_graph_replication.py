from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v16_graph_replication as R
from test_v16_graph_forecast import sample,join


def test_anchor():
    q=np.array([[2.,4.,0.]])
    p=np.array([[0.,8.,0.]])
    assert np.array_equal(R.anchor(q,p),[[1.,6.,0.]])


def test_replay_keys_truth_and_tolerance():
    a=pd.DataFrame({'key':[1,2],'actual':[3,4],'predicted':[3.,4.]})
    assert R.replay_check(a,a.iloc[::-1],['key'],['predicted'])=={'predicted':0.}
    for b in (a.assign(actual=[4,3]),a.assign(predicted=[3.,4.1]),a.assign(key=[1,1]),a.iloc[:1]):
        with pytest.raises(ValueError):R.replay_check(a,b,['key'],['predicted'])


def test_seed_physical_grouping():
    rows=[]
    for seed in R.SEEDS:
        for pid,fam,topo,err in [('p1','f1','chain5',1),('p1','f2','ring5',3),('p2','f3','chain5',6)]:
            for model,v in [('ref',err+seed),('new',seed)]:
                rows.append(dict(training_seed=seed,cohort='validation_topology_shift',topology=topo,physical_id=pid,family=fam,run_id=fam,model=model,ae=v))
    d=pd.DataFrame(rows);s,p=R.aggregate(d,['ae'],[('ref','new')]);r=p[(p.training_seed=='mean_over_seeds')&(p.topology=='all')].iloc[0]
    assert r.gain==4 and r.physical_groups==2 and r.wins==2
    with pytest.raises(ValueError):R.aggregate(d.iloc[:-1],['ae'],[('ref','new')])


def test_seed31_fit_matches_original():
    torch.set_num_threads(2);fs=R.D.families();a=sample(fs[0]);b=sample(fs[24]);m,c,e=R.fit(a,b,True,31,True);n,d,f=R.E.fit(a,b,True,True)
    assert e==f and c==d
    assert all(torch.equal(v,n.state_dict()[k]) for k,v in m.state_dict().items())


def test_fixture_replay_training_and_archive(tmp_path):
    torch.set_num_threads(2);fs=R.D.families();data=join([sample(fs[i],case,origins=(16,20,24,28,32,40,45)) for i in (0,8,16,24,28,36,48,56) for case in ('sham','severe_20db')]);info=data[-1];train=R.E.subset(data,info.cohort.eq('train'));sel=R.E.subset(data,info.cohort.eq('validation_in_range'));val=R.E.subset(data,info.cohort.ne('train'))
    arc=tmp_path/'old';arc.mkdir();first={};points={};qs={};risks={}
    for name,graph in R.MODES.items():
        m,_,be=R.fit(train,sel,graph,31,True);first[name]=m;torch.save(dict(state_dict=m.state_dict(),graph=graph,best_epoch=be),arc/(name+'.pt'));p,q,r=R.E.predict(m,val);points[name]=p;points[name+'_median']=q[...,1];qs[name]=q;risks[name]=r
    for name,t in zip(('point','quantile','risk'),R.E.ledgers(val,points,qs,risks)):t.to_csv(arc/(name+'_predictions.csv'),index=False)
    first,ep,checks=R.replay(arc,val);assert max(v for c in checks.values() for v in c.values())<1e-5
    pieces=[R.ledgers(val,first,31)];models={};curves={};epochs={f'31_{k}':v for k,v in ep.items()}
    for seed in R.SEEDS[1:]:
        pair={}
        for name,graph in R.MODES.items():
            m,c,e=R.fit(train,sel,graph,seed,True);pair[name]=m;models[(seed,name)]=m;curves[(seed,name)]=c;epochs[f'{seed}_{name}']=e
        pieces.append(R.ledgers(val,pair,seed))
    tables=R.review(*(pd.concat([v[j] for v in pieces],ignore_index=True) for j in range(3)))
    assert tables['point_active_summary'].model.nunique()==9
    assert tables['point_active_summary'].training_seed.nunique()==4
    meta={'role':R.ROLE};R.save(tmp_path,meta,True,tables,models,curves,epochs,checks,recheck=False);out=R.output(tmp_path,True);R.verify_archive(out,meta,True)
    with pytest.raises(FileExistsError):R.save(tmp_path,meta,True,tables,models,curves,epochs,checks,recheck=False)
    (out/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):R.verify_archive(out,meta,True)
