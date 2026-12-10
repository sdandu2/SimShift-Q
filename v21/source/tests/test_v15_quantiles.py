from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.benchmarks import v15_quantiles as Q
from simshift_q.benchmarks.v14_history import prepare_common

def test_order_gate_and_gradient():
    torch.manual_seed(31);torch.set_num_threads(2);m=Q.QuantilePatch(2.)
    x=torch.randn(4,16,5);s=torch.randn(4,5,3);s[:,:,0]=1;s[:,0,0]=0
    q=m(x,s);Q.validate_quantiles(q.detach().numpy(),s.numpy());assert q.shape==(4,5,3)
    Q.pinball(q,torch.ones(4,5)).mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def test_pinball_and_empirical():
    assert np.allclose(Q.pinball(torch.tensor([[[1.,2.,3.]]]),torch.tensor([[4.]])).numpy(),[[[.3,1.,.9]]])
    y=np.tile(np.arange(1,11)[:,None],(1,5));s=np.ones((10,5,3));sv=np.ones((2,5,3));sv[0,1,0]=0
    q,l=Q.empirical(y,s,sv);assert np.array_equal(l[0],[1,5,9]);assert (q[0,1]==0).all()
    bad=q.copy();bad[1,1,0]=100
    with pytest.raises(AssertionError):Q.validate_quantiles(bad,sv)

@pytest.fixture(scope='module')
def result():
    torch.set_num_threads(2);root=Path(__file__).resolve().parents[1];f=root/'data/processed/dataset_v9_coherence_aware'
    t=pd.read_csv(f/'train_run_manifest.csv');v=pd.read_csv(f/'validation_run_manifest.csv');t['cohort']='train';v['cohort']=np.where(v.seed==15000,'validation_in_range','validation_shift')
    data=prepare_common(root,pd.concat([t,v],ignore_index=True),strict=False)
    refs={'patchtst_shared':data.future['validation'][:,:,0].astype(np.float32)}
    r=Q.develop(data,refs,quick=True);return data,r

def test_pipeline(result):
    data,r=result;assert len(r['curve'])==2 and len(r['interval_paired'])==4
    p=r['quantiles'];assert (p.q10<=p.q50).all() and (p.q50<=p.q90).all();assert (p.loc[p.scheduled_active==0,['q10','q50','q90']]==0).all().all()
    assert p.covered.eq((p.q10<=p.actual)&(p.actual<=p.q90)).all()
    assert np.allclose(p.interval_score,p.width+10*np.maximum(p.q10-p.actual,0)+10*np.maximum(p.actual-p.q90,0))
    assert set(r['scores'].model)=={'patchtst_shared',Q.MODEL,Q.EMPIRICAL}

def test_save_and_replay(result,tmp_path):
    data,r=result
    for n in Q.SOURCES:
        d=tmp_path/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(data.root/n,d)
    d=tmp_path/Q.C.OUT/'provenance.json';d.parent.mkdir(parents=True);d.write_text('{}')
    out=Q.save(tmp_path,r);p=json.loads((out/'provenance.json').read_text());assert p['quick_smoke'] and all(Q.B.hash_file(out/k)==v for k,v in p['output_sha256'].items())
    m=Q.QuantilePatch(data.scaler['target_std']);m.load_state_dict(torch.load(out/'quantile.pt',weights_only=True,map_location='cpu'))
    x,s=Q.B.inputs(data,'validation');assert np.array_equal(Q.predict(m,x,s),Q.predict(r['model'],x,s))
    with pytest.raises(FileExistsError):Q.save(tmp_path,r)
