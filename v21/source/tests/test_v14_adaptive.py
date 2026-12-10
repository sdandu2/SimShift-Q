from pathlib import Path
import shutil,json
import numpy as np
import pandas as pd
import pytest
from simshift_q.benchmarks.v14_history import prepare_common
from simshift_q.benchmarks.v14_adaptive import (prepare,labels,known_eligibility,hurdle,develop,save,run,BASE,POLICIES,SOURCES,LOCK_FILE)
from simshift_q.benchmarks.v12 import hash_file

@pytest.fixture(scope='module')
def fixture_data():
    root=Path(__file__).resolve().parents[1]; folder=root/'data/processed/dataset_v9_coherence_aware'
    train=pd.read_csv(folder/'train_run_manifest.csv');val=pd.read_csv(folder/'validation_run_manifest.csv')
    train['cohort']='train';val['cohort']=np.where(val.seed==15000,'validation_in_range','validation_shift')
    return prepare_common(root,pd.concat([train,val],ignore_index=True),strict=False)

def test_same_origins_and_train_scaling(fixture_data):
    d=fixture_data;inputs,scaler=prepare(d)
    assert scaler['fit_split']=='train'
    for s in ('train','validation'):
        x=inputs[s];assert np.array_equal(x['history'][:,:95],x['physics'][:,:95]);assert x['history'].shape[1]==99
        assert x['risk']['physics'].shape[1]==19 and x['risk']['history'].shape[1]==95
        assert np.array_equal(labels(d,s)[0],known_eligibility(d.future[s]))
    assert np.allclose(inputs['train']['physics'][:,-4:].mean(axis=0),0,atol=1e-6)

def test_hurdle_ineligible_fallback_and_schedule():
    schedule=np.zeros((3,5,3));schedule[0,:3,0]=1;schedule[1,:2,0]=1;schedule[2,0,0]=1
    base=schedule[:,:,0]*2;conditional=schedule[:,:,0]*4
    p=np.array([.75,1.,1.]);eligible=known_eligibility(schedule)
    got=hurdle(base,conditional,p,eligible,schedule)
    assert np.array_equal(got[0],[1,1,1,0,0]);assert not got[1].any();assert np.array_equal(got[2],base[2])

def test_quick_end_to_end_and_new_directory(fixture_data,tmp_path):
    d=fixture_data;res=develop(d,quick=True)
    assert set(res['scores'].model)==set(POLICIES);assert len(res['paired_gains'])==2*(len(POLICIES)-1)
    p=res['predictions'];assert (p.predicted>=0).all();assert (p.loc[p.scheduled_active==0,'predicted']==0).all()
    assert p.groupby('model').size().nunique()==1
    assert len(res['risk_metrics'])==6 and res['risk_windows'].calibrated_probability.between(0,1).all()
    assert res['training_counts']['eligible']==res['training_counts']['conditional_positive']+res['training_counts']['eligible_zero']
    for path in SOURCES:
        target=tmp_path/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(d.root/path,target)
    for path in ('data/v14_development/trace_files_sha256.json',LOCK_FILE):
        target=tmp_path/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_text('{}',encoding='utf-8')
    out=save(tmp_path,res);prov=json.loads((out/'provenance.json').read_text())
    for path,digest in prov['output_sha256'].items():assert hash_file(out/path)==digest
    assert prov['quick_smoke'] and 'risk_windows.csv' in prov['output_sha256']
    with pytest.raises(FileExistsError):save(tmp_path,res)
    with pytest.raises(FileExistsError):run(tmp_path,quick=True)
