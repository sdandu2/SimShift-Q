from pathlib import Path
import runpy
import numpy as np
import pandas as pd
import pytest
import torch
from simshift_q.benchmarks import v15_foundations as F
from simshift_q.benchmarks.v14_history import prepare_common
ROOT=Path(__file__).resolve().parents[1]
W=runpy.run_path(str(ROOT/'scripts/v15_foundation_worker.py'))

def test_worker_context_and_shapes(tmp_path):
    x=np.arange(32,dtype=np.float32).reshape(2,16);p=tmp_path/'in.npz';np.savez(p,history=x);assert np.array_equal(W['checked_context'](p),x)
    np.savez(p,history=x,actual=np.ones(2))
    with pytest.raises(ValueError):W['checked_context'](p)
    class Chronos:
        def predict_quantiles(self,inputs,**kw):
            assert kw['cross_learning'] is False and kw['prediction_length']==5 and all(a.shape==(16,) for a in inputs)
            return [torch.zeros(1,5,3) for _ in inputs],None
    class Times:
        def forecast(self,horizon,inputs):
            assert horizon==5;return None,np.broadcast_to(np.arange(10),(len(inputs),5,10))
    assert W['chronos_quantiles'](Chronos(),x,2).shape==(2,5,3)
    assert np.array_equal(W['timesfm_quantiles'](Times(),x,2)[0,0],[1,5,9])

def test_gate_and_rolling():
    s=np.ones((2,5,3));s[0,1,0]=0;q=np.broadcast_to([4,-1,2],(2,5,3));g=F.gate(q,s)
    assert np.array_equal(g[0,0],[0,2,4]) and (g[0,1]==0).all()
    with pytest.raises(AssertionError):F.gate(q*np.nan,s)
    x=np.tile(np.arange(16),(2,1));r=F.rolling(x,s);assert np.array_equal(r[0,0],[1,7,14])

@pytest.fixture(scope='module')
def data():
    f=ROOT/'data/processed/dataset_v9_coherence_aware';t=pd.read_csv(f/'train_run_manifest.csv');v=pd.read_csv(f/'validation_run_manifest.csv');t['cohort']='train';v['cohort']=np.where(v.seed==15000,'validation_in_range','validation_shift');return prepare_common(ROOT,pd.concat([t,v],ignore_index=True),strict=False)

def test_ledger_alignment(data):
    q=F.rolling(F.history(data),data.future['validation']);ledger=F.Q.interval_ledger(data,{F.Q.MODEL:q});assert np.array_equal(F.aligned_q(data,ledger.sample(frac=1,random_state=31),F.Q.MODEL),q)
    ledger.loc[0,'actual']+=1
    with pytest.raises(AssertionError):F.aligned_q(data,ledger,F.Q.MODEL)

def test_evaluation(data):
    s=data.future['validation'];q=F.rolling(F.history(data),s);base={F.Q.MODEL:q,F.Q.EMPIRICAL:q};r=F.evaluate(data,{},base,{'chronos2':q,'timesfm25':q});assert len(r['interval_paired'])==24;assert (r['interval_paired'].gain==0).all();assert set(r['scores'].model)=={F.Q.MODEL,F.Q.EMPIRICAL,'chronos2','timesfm25','last_value','rolling_history_quantile'}

def test_exchange_integrity(data,tmp_path):
    import json, shutil
    for n in F.SOURCES:
        p=tmp_path/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    p=tmp_path/F.Q.OUT/'provenance.json';p.parent.mkdir(parents=True);p.write_text('{}')
    path=F.export(tmp_path,data);q=F.rolling(F.history(data),data.future['validation'])
    for n,(repo,pkg) in F.MODELS.items():
        meta=dict(model=n,repo=repo,package_version=pkg,smoke=False,input_sha256=F.B.hash_file(path),worker_sha256=F.B.hash_file(tmp_path/'scripts/v15_foundation_worker.py'),revision='a'*40,weights_sha256={'model.safetensors':'b'*64})
        np.savez(path.parent/f'{n}.npz',quantiles=q,metadata=np.array(json.dumps(meta)))
    new,records=F.read_outputs(tmp_path,data);assert all(np.array_equal(v,q) for v in new.values())
    r=F.evaluate(data,{}, {F.Q.MODEL:q,F.Q.EMPIRICAL:q},new);out=F.save(tmp_path,r,records);p=json.loads((out/'provenance.json').read_text());assert all(F.B.hash_file(out/k)==v for k,v in p['output_sha256'].items())
    with pytest.raises(FileExistsError):F.save(tmp_path,r,records)
    with pytest.raises(FileExistsError):F.export(tmp_path,data)
    path.write_bytes(b'bad')
    with pytest.raises(AssertionError):F.read_outputs(tmp_path,data)
