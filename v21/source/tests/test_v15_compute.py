from pathlib import Path
import runpy
import numpy as np
import pytest

M=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/benchmark_v15_compute.py'))

def test_sample_and_feature_order():
    a=M['fixed_indices'](4224);assert len(set(a))==128;np.testing.assert_array_equal(a,M['fixed_indices'](4224))
    x=np.arange(160,dtype=np.float32).reshape(2,16,5);s=np.arange(30,dtype=np.float32).reshape(2,5,3)
    y=M['history_features'](x,s);assert y.shape==(2,95);np.testing.assert_array_equal(y[:,:80],x.reshape(2,80));np.testing.assert_array_equal(y[:,80:],s.reshape(2,15))

def test_replay_rejects_invalid():
    assert M['check_replay'](np.zeros((2,5)),np.zeros((2,5)))==0
    for bad in [np.ones((2,5)),np.zeros((2,4)),np.full((2,5),np.nan)]:
        with pytest.raises(AssertionError):M['check_replay'](bad,np.zeros((2,5)))

def test_timing_common_workload():
    observed=[]
    def fn(ix):observed.append(ix.copy());return np.zeros((len(ix),5))
    ix=np.arange(128);r=M['timed_calls'](fn,ix,32,repeats=3,warmup=5)
    assert len(r)==12 and len(observed)==17
    for k in range(3):np.testing.assert_array_equal(np.concatenate(observed[5+4*k:9+4*k]),ix)
    s=M['summarize']([dict(model='fixture',**v) for v in r]);assert s.iloc[0].calls==12;assert s.iloc[0].windows_per_second>0
    with pytest.raises(ValueError):M['timed_calls'](fn,ix,30)

def test_hash_rejects_corruption(tmp_path):
    p=tmp_path/'x';p.write_text('ok');ledger={'x':M['sha'](p)};M['check_hashes'](tmp_path,ledger);p.write_text('changed')
    with pytest.raises(ValueError):M['check_hashes'](tmp_path,ledger)

def test_export_and_overwrite(tmp_path,monkeypatch):
    import json
    import pandas as pd
    for rel in (M['C1'],M['E1']):
        folder=tmp_path/rel;folder.mkdir(parents=True);(folder/'provenance.json').write_text('{}')
    pd.DataFrame({'model':['fixture'],'forecast_seconds':[1.]}).to_csv(tmp_path/M['E1']/'foundation_resources.csv',index=False)
    expected=np.arange(128,dtype=float)[:,None]
    monkeypatch.setitem(M['run'].__globals__,'load',lambda root:({'fixture':(lambda ix:expected[ix],expected,0,[],'point')},128))
    M['run'](tmp_path);dest=tmp_path/M['OUT'];p=json.loads((dest/'provenance.json').read_text());M['check_hashes'](dest,p['output_sha256'])
    assert len(pd.read_csv(dest/'latency_summary.csv'))==2
    with pytest.raises(FileExistsError):M['run'](tmp_path)
