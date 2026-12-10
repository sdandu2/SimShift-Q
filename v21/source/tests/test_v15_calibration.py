from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.benchmarks import v15_calibration as C
from simshift_q.benchmarks import v15_modular as M
from simshift_q.benchmarks import v15_hurdle as H
from simshift_q.benchmarks.v14_history import prepare_common


def test_family_split_deterministic_disjoint():
    seeds=np.repeat(np.arange(48),22)
    f,c=C.split_families(seeds,np.arange(100,116))
    assert len(np.unique(seeds[f]))==36 and len(np.unique(seeds[c]))==12
    assert not (f&c).any() and (f|c).all()
    assert np.array_equal(c,C.split_families(seeds,np.arange(100,116))[1])
    with pytest.raises(AssertionError):C.split_families(seeds,[0])


def test_scale_fit_only_and_shapes():
    rng=np.random.default_rng(31);x=rng.normal(size=(20,16,5));f=np.arange(20)<15
    m,s=C.fit_scale(x,f);x[~f]+=1e6
    m2,s2=C.fit_scale(x,f);assert np.array_equal(m,m2) and np.array_equal(s,s2)
    assert np.allclose(C.transform(x,m,s)[f].mean((0,1)),0,atol=1e-6)
    model=C.RiskOnly();out=model(torch.randn(3,16,5),torch.randn(3,5,3));out.sum().backward()
    assert out.shape==(3,) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.fixture(scope='module')
def result():
    torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1];folder=root/'data/processed/dataset_v9_coherence_aware'
    t=pd.read_csv(folder/'train_run_manifest.csv');v=pd.read_csv(folder/'validation_run_manifest.csv')
    t['cohort']='train';v['cohort']=np.where(v.seed==15000,'validation_in_range','validation_shift')
    data=prepare_common(root,pd.concat([t,v],ignore_index=True),strict=False)
    refs={n:data.future['validation'][:,:,0].astype(np.float32)*(.8+i*.1) for i,n in enumerate(H.REFERENCES)}
    e,z=H.labels(data,'validation');ix=data.indexes['validation'];p=np.full(len(ix),.25)
    risk=ix[['run_id','forecast_origin_bin']].assign(seed=H.family_ids(data,'validation'),cohort=ix.run_id.map(data.manifests['validation'].set_index('run_id').cohort),risk_variant='history',eligible=e,zero_label=z,raw_probability=p,calibrated_probability=p)
    h=H.align_risk(data,risk);r=H.develop(data,refs,h,quick=True,device='cpu')
    refs=M.align_predictions(data,refs,r['predictions']);j=H.align_risk(data,r['risk_windows'].query("risk_variant=='joint_raw'").assign(risk_variant='history'))
    res=C.develop(data,refs,h,j,r['models']['conditional'],r['models']['joint'],quick=True,strict=False)
    return data,res,refs


def test_pipeline_and_calibration(result):
    data,r,refs=result
    assert len(r['curve'])==2 and set(r['scores'].model)==set(refs)|set(M.NEW)|set(C.NEW)
    assert r['partitions'].groupby('seed').partition.nunique().max()==1
    assert set(r['calibration_windows'].seed)==set(r['partitions'].query("partition=='risk_calibration'").seed)
    p=r['predictions'];assert (p.predicted>=0).all() and (p.loc[p.scheduled_active==0,'predicted']==0).all()
    assert r['risk_windows'].calibrated_probability.between(0,1).all()
    raw=r['risk_windows'].query("risk_variant=='risk_only_raw'");cal=r['risk_windows'].query("risk_variant=='risk_only_calibrated'")
    assert np.array_equal(raw.raw_probability,cal.raw_probability)
    e,_=H.labels(data,'validation');ix=data.indexes['validation'];keys=pd.MultiIndex.from_arrays([np.repeat(ix.run_id.to_numpy(),5),np.repeat(ix.forecast_origin_bin.to_numpy(),5),np.tile(np.arange(1,6),len(ix))],names=H.B.KEYS)
    for n in C.NEW:
        a=p[p.model==n].set_index(H.B.KEYS).reindex(keys).predicted.to_numpy().reshape(-1,5);assert np.allclose(a[~e],refs[H.BASE][~e])
    assert len(r['risk_paired_gains'])==6


def test_export_and_no_overwrite(result,tmp_path):
    data,r,_=result
    for n in C.SOURCES:
        d=tmp_path/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(data.root/n,d)
    d=tmp_path/H.OUT/'provenance.json';d.parent.mkdir(parents=True,exist_ok=True);d.write_text('{}')
    out=C.save(tmp_path,r);p=json.loads((out/'provenance.json').read_text());assert p['quick_smoke'] and all(H.B.hash_file(out/k)==v for k,v in p['output_sha256'].items())
    model=C.RiskOnly();model.load_state_dict(torch.load(out/'risk_only.pt',map_location='cpu',weights_only=True))
    with pytest.raises(FileExistsError):C.save(tmp_path,r)


def test_calibration_labels_cannot_change_encoder_weights():
    torch.set_num_threads(2)
    rng=np.random.default_rng(31);n=32
    p=dict(x=rng.normal(size=(n,16,5)).astype(np.float32),s=rng.normal(size=(n,5,3)).astype(np.float32),z=np.arange(n)%2==0,f=np.arange(n)<24,c=np.arange(n)>=24,seeds=np.repeat(np.arange(4),8))
    m,a,b,_,_=C.fit_risk(p,quick=True)
    z=p['z'].copy();z[p['c']]=~z[p['c']]
    m2,a2,b2,_,_=C.fit_risk(dict(p,z=z),quick=True)
    assert all(torch.equal(v,m2.state_dict()[k]) for k,v in m.state_dict().items())
    assert not np.allclose([a,b],[a2,b2])
