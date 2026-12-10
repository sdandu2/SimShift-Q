from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.models.lightweight_temporal import ARCHITECTURES,build_backbone,CausalConv
from simshift_q.benchmarks.v14_history import prepare_common
from simshift_q.benchmarks.v14_matched import score_development
from simshift_q.benchmarks.v15_lightweight import (REFERENCES,REF,LEDGER,LOCK_FILE,SOURCES,inputs,align_references,develop,save,run)
from simshift_q.benchmarks.v12 import hash_file

@pytest.fixture(scope='module')
def fixture_data():
    root=Path(__file__).resolve().parents[1];folder=root/'data/processed/dataset_v9_coherence_aware'
    t=pd.read_csv(folder/'train_run_manifest.csv');v=pd.read_csv(folder/'validation_run_manifest.csv')
    t['cohort']='train';v['cohort']=np.where(v.seed==15000,'validation_in_range','validation_shift')
    return prepare_common(root,pd.concat([t,v],ignore_index=True),strict=False)

@pytest.fixture(scope='module')
def fixture_references(fixture_data):
    d=fixture_data;schedule=d.future['validation'][:,:,0]
    refs={REFERENCES[0]:schedule.astype(np.float32),REFERENCES[1]:schedule.astype(np.float32)*.8}
    return refs,score_development(d,refs)[2]

@pytest.mark.parametrize('name',ARCHITECTURES)
def test_backbone_shape_and_gradients(name):
    m=build_backbone(name);x=torch.randn(3,16,5);f=torch.randn(3,5,3)
    y=m(x,f);assert y.shape==(3,5) and torch.isfinite(y).all()
    y.square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with pytest.raises(ValueError):m(x,torch.zeros(3,5,7))

def test_nlinear_anchor_and_causal_conv():
    model=build_backbone('nlinear');x=torch.randn(4,16,5);f=torch.randn(4,5,3)
    shifted=x.clone();shifted[:,:,0]+=3.
    assert torch.allclose(model(shifted,f),model(x,f)+3,atol=1e-6)
    conv=CausalConv(2,3,3,dilation=2);h=torch.randn(1,2,16);alt=h.clone();alt[:,:,9:]+=10
    assert torch.equal(conv(h)[:,:,:9],conv(alt)[:,:,:9])

def test_reference_alignment_rejects_wrong_keys_truth_and_schedule(fixture_data,fixture_references):
    refs,ledger=fixture_references
    aligned=align_references(fixture_data,ledger.sample(frac=1,random_state=31))
    for n in refs:assert np.array_equal(aligned[n],refs[n])
    for col in ('actual','scheduled_active','forecast_origin_bin'):
        corrupt=ledger.copy();corrupt.loc[0,col]+=1
        with pytest.raises(AssertionError):align_references(fixture_data,corrupt)
    with pytest.raises(AssertionError):align_references(fixture_data,ledger.iloc[1:])
    with pytest.raises(AssertionError):align_references(fixture_data,pd.concat([ledger,ledger.iloc[:1]]))

def test_end_to_end_fixture_and_no_overwrite(fixture_data,fixture_references,tmp_path):
    d=fixture_data;refs,_=fixture_references
    x,f=inputs(d,'train');assert x.shape[1:]==(16,5) and f.shape[1:]==(5,3)
    result=develop(d,refs,quick=True,device='cpu')
    assert set(result['models'])==set(ARCHITECTURES)
    assert set(result['scores'].model)==set(ARCHITECTURES)|set(REFERENCES)
    assert len(result['paired_gains'])==16 and len(result['cpu_timing'])==8
    p=result['predictions'];assert p.groupby('model').size().nunique()==1
    assert (p.predicted>=0).all() and (p.loc[p.scheduled_active==0,'predicted']==0).all()
    for path in SOURCES:
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(d.root/path,dst)
    for path in (LEDGER,LOCK_FILE,REF/'lock.json'):
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text('{}',encoding='utf-8')
    out=save(tmp_path,result);prov=json.loads((out/'provenance.json').read_text())
    assert prov['quick_smoke'] and 'learning_curves.png' in prov['output_sha256']
    for path,digest in prov['output_sha256'].items():assert hash_file(out/path)==digest
    with pytest.raises(FileExistsError):save(tmp_path,result)
    with pytest.raises(FileExistsError):run(tmp_path,quick=True)
