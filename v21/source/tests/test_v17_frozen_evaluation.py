from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v17_frozen_evaluation as B
from test_v16_topology_dataset import fixture
ROOT=Path(__file__).resolve().parents[1]

def test_guard_boundary_and_no_target():
    m=np.full((3,5),4.);last=np.full((3,5),2.);roll=np.full((3,5),.5)
    a,g=B.policies(m,last,roll,np.array([0.,1.,1.0001]));assert np.all(a==3) and np.all(g[:2]==.5) and np.all(g[2]==3)

def test_primary_equal_physical_and_seed_loss():
    rows=[]
    # One run per family with variable number of steps, equal family weights.
    for seed in B.SEEDS:
        for i in range(20):
            for topo in B.A.NOVEL:
                for model in B.POINTS:
                    val=(1. if seed==31 else 2.) if model==B.PRIMARY else 4.
                    for j in range(1+(topo=='chain5')*4):rows.append(dict(cohort=B.A.PRIMARY,topology=topo,physical_id=str(i),family=f'{i}/{topo}',run_id=f'{i}/{topo}',model=model,ae=val))
    # Build separate frames so training seeds are not mixed before physical reduction.
    df=pd.DataFrame(rows);n=len(df)//3;phys=pd.concat([B.physical_table(df.iloc[k*n:(k+1)*n],['ae'],s,'point_active') for k,s in enumerate(B.SEEDS)])
    s,p,a=B.summaries(phys);decision=B.primary_result(p,s,False)
    assert decision['status']=='CRITERION_MET' and decision['physical_groups']==20 and decision['wins']==20
    assert decision['gain']==pytest.approx(4-5/3)
    assert B.primary_result(p,s,True)['status']=='SMOKE_ONLY_NO_CONFIRMATION_DECISION'
    with pytest.raises(ValueError):B.summaries(phys.iloc[:-1])
    # Non-positive lower bound must not pass.
    p.loc[p.candidate.eq(B.PRIMARY),'ci_low']=0.;assert B.primary_result(p,s,False)['status']=='CRITERION_NOT_MET'

def test_exact_threshold_and_undefined():
    r=pd.DataFrame(dict(cohort=['smoke']*3,topology=['chain3']*3,model=['graph_transformer']*3,eligible=[True]*3,zero=[True,False,False],probability=[.5,.5,.1],brier=[.25,.25,.01],log_loss=[.7,.7,.1]))
    th={f'31/graph_transformer/{x}':v for x,v in [('fixed_0p5',.5),('inrange_fpr_0.01',.5000000000000001),('inrange_fpr_0.05',.1)]}
    o=B.risk_metrics(r,31,th);v=o[(o.topology=='all')&(o.policy=='fixed_0p5')].iloc[0];assert v.tp==1 and v.fp==1
    v=o[(o.topology=='all')&(o.policy=='inrange_fpr_0.01')].iloc[0];assert v.tp==0 and v.fp==0 and np.isnan(v.precision)

def test_smoke_collection(tmp_path):
    d=tmp_path/'data';(d/'families').mkdir(parents=True);fs=B.A.families(True)
    for f in fs:B.A.generate_family(ROOT,d,f,'test',fixture)
    data=B.collect(ROOT,d,dict(families=fs,smoke=True));assert len(data[-1])==2520 and data[0].shape==(2520,16,5,9)
    assert set(data[-1].topology)==set(B.A.GRAPHS)
    base,q=B.E.baselines(data);assert np.all(q[data[4][...,0]==0]==0)

def test_checkpoint_loader(tmp_path):
    for seed in B.SEEDS:
        for name in B.MODES:
            path=tmp_path/B.F.BASE/B.F.STAGES['e1' if seed==31 else 'e2'][0];path.mkdir(parents=True,exist_ok=True)
            m=B.E.GraphTemporal(name=='graph_transformer');ck=dict(state_dict=m.state_dict(),graph=m.graph,best_epoch=1,training_seed=seed)
            f=path/(f'{name}.pt' if seed==31 else f'{seed}_{name}.pt');torch.save(ck,f);loaded=B.load_model(tmp_path,seed,name);assert not loaded.training
            for a,b in zip(m.parameters(),loaded.parameters()):assert torch.equal(a,b)

def test_archive_integrity(tmp_path):
    meta=dict(role=B.ROLE,smoke=True);names={f'{s}_{k}.csv.gz' for s in B.SEEDS for k in ('point','quantile','risk')}|{'physical_seed_losses.csv','physical_mean_losses.csv','summary.csv','paired.csv','risk_operating_points.csv','primary.json','REPORT.md'}
    for name in names:(tmp_path/name).write_text('{}')
    B.F.write(tmp_path/'provenance.json',dict(**meta,output_sha256={n:B.F.sha(tmp_path/n) for n in names}));assert B.verify_archive(tmp_path,meta)=={}
    (tmp_path/'REPORT.md').write_text('corrupt')
    with pytest.raises(ValueError):B.verify_archive(tmp_path,meta)
