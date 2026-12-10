from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.benchmarks import v15_hurdle as H
from simshift_q.benchmarks.v14_history import prepare_common

@pytest.fixture(scope='module')
def data():
    root=Path(__file__).resolve().parents[1];folder=root/'data/processed/dataset_v9_coherence_aware'
    t=pd.read_csv(folder/'train_run_manifest.csv');v=pd.read_csv(folder/'validation_run_manifest.csv')
    t['cohort']='train';v['cohort']=np.where(v.seed==15000,'validation_in_range','validation_shift')
    return prepare_common(root,pd.concat([t,v],ignore_index=True),strict=False)

@pytest.fixture(scope='module')
def refs(data):
    return {n:data.future['validation'][:,:,0].astype(np.float32)*(.8+i*.1) for i,n in enumerate(H.REFERENCES)}

@pytest.fixture(scope='module')
def risk(data):
    e,z=H.labels(data,'validation');ix=data.indexes['validation'];p=np.full(len(ix),.25)
    return ix[['run_id','forecast_origin_bin']].assign(seed=H.family_ids(data,'validation'),cohort=ix.run_id.map(data.manifests['validation'].set_index('run_id').cohort),risk_variant='history',eligible=e,zero_label=z,raw_probability=p,calibrated_probability=p)

def test_joint_shapes_gradients_and_masks():
    m=H.JointHurdle(1,2);x=torch.randn(4,16,5);s=torch.randn(4,5,3);c,l=m(x,s);assert c.shape==(4,5) and l.shape==(4,)
    y=torch.randn(4,5);e=torch.tensor([True,True,False,False]);z=torch.tensor([False,True,False,True]);loss,*_=H.joint_loss(c,l,y,e,z);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    c=c.detach().requires_grad_();l=l.detach().requires_grad_();loss,*_=H.joint_loss(c,l,y,e,z);loss.backward();assert c.grad[1:].abs().sum()==0 and l.grad[2:].abs().sum()==0
    loss,*_=H.joint_loss(c,l,y,~torch.ones(4,dtype=torch.bool),z);assert loss.item()==0

def test_ledger_alignment(data,refs,risk):
    ledger=H.B.score_development(data,refs)[2]
    actual=H.align_forecasts(data,{k:refs[k] for k in H.B.REFERENCES},ledger.sample(frac=1,random_state=31))
    assert all(np.array_equal(actual[k],refs[k]) for k in refs)
    for col in ('actual','scheduled_active','forecast_origin_bin'):
        bad=ledger.copy();bad.loc[0,col]+=1
        with pytest.raises(AssertionError):H.align_forecasts(data,{},bad)
    r=H.align_risk(data,risk.sample(frac=1,random_state=31));assert np.array_equal(r.run_id,risk.run_id)
    for col in ('zero_label','seed','raw_probability'):
        bad=risk.copy();bad.loc[0,col]+=2
        with pytest.raises(AssertionError):H.align_risk(data,bad)

def test_pipeline_export(data,refs,risk,tmp_path):
    r=H.develop(data,refs,H.align_risk(data,risk),quick=True,device='cpu');assert set(r['models'])=={'conditional','joint'}
    assert set(r['scores'].model)==set(H.REFERENCES)|set(H.POLICIES)
    p=r['predictions'];assert (p.predicted>=0).all() and (p.loc[p.scheduled_active==0,'predicted']==0).all()
    e,_=H.labels(data,'validation');base=refs[H.BASE]
    for name in H.POLICIES:
        ledger=p[p.model==name];ix=data.indexes['validation'];keys=pd.MultiIndex.from_arrays([np.repeat(ix.run_id.to_numpy(),5),np.repeat(ix.forecast_origin_bin.to_numpy(),5),np.tile(np.arange(1,6),len(ix))],names=H.B.KEYS)
        arr=ledger.set_index(H.B.KEYS).reindex(keys).predicted.to_numpy().reshape(-1,5);assert np.allclose(arr[~e],base[~e])
    joint=r['risk_windows'].query("risk_variant=='joint_raw'");assert np.array_equal(joint.raw_probability,joint.calibrated_probability)
    for n in H.SOURCES:
        d=tmp_path/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(data.root/n,d)
    for n in (H.B.OUT/'provenance.json',H.B.REF/'lock.json',H.B.LEDGER):
        d=tmp_path/n;d.parent.mkdir(parents=True,exist_ok=True);d.write_text('{}')
    out=H.save(tmp_path,r);prov=json.loads((out/'provenance.json').read_text());assert prov['quick_smoke'] and all(H.B.hash_file(out/k)==v for k,v in prov['output_sha256'].items())
    with pytest.raises(FileExistsError):H.save(tmp_path,r)
