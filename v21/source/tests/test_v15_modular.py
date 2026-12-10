from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.benchmarks import v15_modular as M
from simshift_q.benchmarks import v15_hurdle as H
from simshift_q.benchmarks.v14_history import prepare_common

@pytest.fixture(scope='module')
def fixture():
    torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1];folder=root/'data/processed/dataset_v9_coherence_aware'
    t=pd.read_csv(folder/'train_run_manifest.csv');v=pd.read_csv(folder/'validation_run_manifest.csv')
    t['cohort']='train';v['cohort']=np.where(v.seed==15000,'validation_in_range','validation_shift')
    data=prepare_common(root,pd.concat([t,v],ignore_index=True),strict=False)
    refs={n:data.future['validation'][:,:,0].astype(np.float32)*(.8+i*.1) for i,n in enumerate(H.REFERENCES)}
    e,z=H.labels(data,'validation');ix=data.indexes['validation'];p=np.full(len(ix),.25)
    risk=ix[['run_id','forecast_origin_bin']].assign(seed=H.family_ids(data,'validation'),cohort=ix.run_id.map(data.manifests['validation'].set_index('run_id').cohort),risk_variant='history',eligible=e,zero_label=z,raw_probability=p,calibrated_probability=p)
    r=H.develop(data,refs,H.align_risk(data,risk),quick=True,device='cpu')
    aligned=M.align_predictions(data,refs,r['predictions'].sample(frac=1,random_state=31))
    joint=H.align_risk(data,r['risk_windows'].query("risk_variant=='joint_raw'").assign(risk_variant='history'))
    return data,aligned,H.align_risk(data,risk),joint,r

def test_modular_replay_and_fallback(fixture,tmp_path):
    data,refs,h,j,r=fixture
    (tmp_path/'models').mkdir()
    for name,model in r['models'].items():torch.save(model.state_dict(),tmp_path/'models'/f'{name}.pt')
    result=M.replay_and_compose(data,refs,h,j,*M.load_models(data,tmp_path));p=result['predictions'];assert set(p.model)==set(M.REFS)|set(M.NEW)
    assert (p.predicted>=0).all() and (p.loc[p.scheduled_active==0,'predicted']==0).all()
    e,_=H.labels(data,'validation');ix=data.indexes['validation'];keys=pd.MultiIndex.from_arrays([np.repeat(ix.run_id.to_numpy(),5),np.repeat(ix.forecast_origin_bin.to_numpy(),5),np.tile(np.arange(1,6),len(ix))],names=H.B.KEYS)
    for name in M.NEW:
        a=p[p.model==name].set_index(H.B.KEYS).reindex(keys).predicted.to_numpy().reshape(-1,5);assert np.allclose(a[~e],refs[H.BASE][~e])
    bad=j.copy();bad['raw_probability']=1-j.raw_probability
    with pytest.raises(AssertionError,match='replay mismatch'):M.replay_and_compose(data,refs,h,bad,*M.load_models(data,tmp_path))

def test_d1_alignment_rejects_corrupt_policy(fixture):
    data,refs,h,j,r=fixture;bad=r['predictions'].copy();i=bad.index[bad.model==H.POLICIES[1]][0];bad.loc[i,'actual']+=1
    with pytest.raises(AssertionError):M.align_predictions(data,{n:refs[n] for n in H.REFERENCES},bad)

def test_save_hashes_and_no_overwrite(fixture,tmp_path):
    import json,shutil
    data,refs,h,j,r=fixture
    result=M.replay_and_compose(data,refs,h,j,r['models']['conditional'],r['models']['joint'])
    for n in M.SOURCES:
        dst=tmp_path/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(data.root/n,dst)
    p=tmp_path/H.OUT/'provenance.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
    out=M.save(tmp_path,result);p=json.loads((out/'provenance.json').read_text());assert p['training'] is False and p['calibration'] is False
    assert all(H.B.hash_file(out/k)==v for k,v in p['output_sha256'].items())
    with pytest.raises(FileExistsError):M.save(tmp_path,result)
