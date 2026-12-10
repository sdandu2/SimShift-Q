from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.models.transformer_temporal import ARCHITECTURES,build_backbone,VariableSelection
from simshift_q.benchmarks.v14_history import prepare_common
from simshift_q.benchmarks.v14_matched import score_development
from simshift_q.benchmarks.v15_transformers import (REFERENCES,V14_REFERENCES,REF,LEDGER,LOCK_FILE,SOURCES,A_OUT,A_SOURCES,align_v15a,develop,save,run,resolve_device,load_reference,EXPECTED_PLAN_SHA256)
from simshift_q.benchmarks.v12 import hash_file

@pytest.fixture(scope='module')
def fixture_data():
    root=Path(__file__).resolve().parents[1];folder=root/'data/processed/dataset_v9_coherence_aware'
    t=pd.read_csv(folder/'train_run_manifest.csv');v=pd.read_csv(folder/'validation_run_manifest.csv')
    t['cohort']='train';v['cohort']=np.where(v.seed==15000,'validation_in_range','validation_shift')
    return prepare_common(root,pd.concat([t,v],ignore_index=True),strict=False)

@pytest.fixture(scope='module')
def fixture_refs(fixture_data):
    d=fixture_data;s=d.future['validation'][:,:,0].astype(np.float32)
    refs={name:s*(.8+.1*i) for i,name in enumerate(REFERENCES)}
    return refs,{name:refs[name] for name in V14_REFERENCES},score_development(d,refs)[2]

@pytest.mark.parametrize('name',ARCHITECTURES)
def test_shapes_gradients_and_known_schedule(name):
    m=build_backbone(name);x=torch.randn(3,16,5);f=torch.randn(3,5,3)
    y=m(x,f);assert y.shape==(3,5) and torch.isfinite(y).all()
    y.square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with pytest.raises(ValueError):m(x,torch.zeros(3,5,7))
    with pytest.raises(ValueError):m(x[:,:8],f)
    m.eval()
    with torch.inference_mode():assert not torch.allclose(m(x,f),m(x,f+1))

def test_shared_patch_channel_independence():
    m=build_backbone('patchtst_shared').eval();x=torch.randn(3,16,5);alt=x.clone();alt[:,:,1]+=8
    with torch.inference_mode():a,b=m.encode_channels(x),m.encode_channels(alt)
    assert torch.allclose(a[:,[0,2,3,4]],b[:,[0,2,3,4]],atol=1e-6)
    assert not torch.allclose(a[:,1],b[:,1])

def test_reference_integrity(fixture_data,fixture_refs):
    refs,v14,ledger=fixture_refs
    actual=align_v15a(fixture_data,v14,ledger.sample(frac=1,random_state=31))
    for n in refs:assert np.allclose(actual[n],refs[n])
    for col in ('actual','scheduled_active','forecast_origin_bin'):
        altered=ledger.copy();altered.loc[0,col]+=1
        with pytest.raises(AssertionError):align_v15a(fixture_data,v14,altered)
    altered=ledger.copy();idx=altered.index[(altered.model==V14_REFERENCES[0])&(altered.scheduled_active==1)][0];altered.loc[idx,'predicted']+=1
    with pytest.raises(AssertionError):align_v15a(fixture_data,v14,altered)
    with pytest.raises(AssertionError):align_v15a(fixture_data,v14,ledger.iloc[1:])
    with pytest.raises(AssertionError):align_v15a(fixture_data,v14,pd.concat([ledger,ledger.iloc[:1]]))

def test_full_v15a_provenance_gate(fixture_data,fixture_refs,tmp_path,monkeypatch):
    from simshift_q.benchmarks import v15_transformers as b
    d=fixture_data;refs,v14,ledger=fixture_refs
    for p in A_SOURCES:
        dest=tmp_path/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(d.root/p,dest)
    for p in (REF/'lock.json',LEDGER,LOCK_FILE):
        dest=tmp_path/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text('{}')
    folder=tmp_path/A_OUT;folder.mkdir(parents=True)
    ledger.to_csv(folder/'predictions.csv',index=False)
    score_development(d,refs)[0].to_csv(folder/'scores.csv',index=False)
    (folder/'scaler.json').write_text(json.dumps(d.scaler))
    cfg=b.load_configuration(d.root)['candidates']['patchtst_condition']
    prov=dict(role='V15_DEVELOPMENT_ONLY_NOT_HELD_OUT_TEST',quick_smoke=False,seed=31,history_bins=16,horizon_bins=5,forecast_origin_bins=[24,45],v14_plan_sha256=EXPECTED_PLAN_SHA256,
        reference_lock_sha256=hash_file(tmp_path/REF/'lock.json'),trace_ledger_sha256=hash_file(tmp_path/LEDGER),generation_lock_sha256=hash_file(tmp_path/LOCK_FILE),
        training_settings={k:cfg[k] for k in ('learning_rate','weight_decay','batch_size','max_epochs','patience')},
        source_sha256={p:hash_file(tmp_path/p) for p in A_SOURCES},output_sha256={p.name:hash_file(p) for p in folder.iterdir()})
    provenance=folder/'provenance.json';provenance.write_text(json.dumps(prov))
    monkeypatch.setattr(b,'load_v14_reference',lambda root:(d,v14,{}))
    _,actual,_=load_reference(tmp_path);assert set(actual)==set(refs)
    prov['quick_smoke']=True;provenance.write_text(json.dumps(prov))
    with pytest.raises(AssertionError):load_reference(tmp_path)
    prov['quick_smoke']=False;provenance.write_text(json.dumps(prov))
    with (folder/'predictions.csv').open('a') as f:f.write('\n')
    with pytest.raises(AssertionError):load_reference(tmp_path)

def test_device_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    assert str(resolve_device('auto'))=='cpu'
    with pytest.raises(RuntimeError):resolve_device('cuda')

def test_pipeline_and_export(fixture_data,fixture_refs,tmp_path):
    d=fixture_data;refs,_,_=fixture_refs
    result=develop(d,refs,quick=True,device='cpu')
    assert set(result['models'])==set(ARCHITECTURES)
    assert set(result['scores'].model)==set(ARCHITECTURES)|set(REFERENCES)
    assert len(result['paired_gains'])==54 and len(result['cpu_timing'])==8
    p=result['predictions'];assert p.groupby('model').size().nunique()==1
    assert (p.predicted>=0).all() and (p.loc[p.scheduled_active==0,'predicted']==0).all()
    for path in SOURCES:
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(d.root/path,dst)
    for path in (LEDGER,LOCK_FILE,REF/'lock.json',A_OUT/'provenance.json'):
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text('{}',encoding='utf-8')
    out=save(tmp_path,result);prov=json.loads((out/'provenance.json').read_text())
    assert prov['quick_smoke'] and 'learning_curves.png' in prov['output_sha256']
    for path,digest in prov['output_sha256'].items():assert hash_file(out/path)==digest
    with pytest.raises(FileExistsError):save(tmp_path,result)
    with pytest.raises(FileExistsError):run(tmp_path,quick=True)
