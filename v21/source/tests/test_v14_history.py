from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import pytest
from test_v14_ablations import _fixture
from simshift_q.benchmarks.v14_history import (prepare_common,history_inputs,develop,save,run,SOURCES,LOCK_FILE,LENGTHS)

def common():
    original=_fixture(Path(__file__).resolve().parents[1]);return original,prepare_common(original.root,pd.concat(list(original.manifests.values()),ignore_index=True),strict=False)

def test_same_origins_and_targets_and_scaler():
    orig,d=common()
    for s in ('train','validation'):
        mask=orig.indexes[s].forecast_origin_bin>=24
        assert d.indexes[s].forecast_origin_bin.tolist()==orig.indexes[s].loc[mask,'forecast_origin_bin'].tolist()
        assert d.indexes[s].run_id.tolist()==orig.indexes[s].loc[mask,'run_id'].tolist()
        assert np.array_equal(d.arrays[s]['y'],orig.arrays[s]['y'][mask])
        assert np.array_equal(d.arrays[s]['X'][:,-16:,:],orig.arrays[s]['X'][mask])
        assert np.array_equal(d.future[s],orig.future[s][mask])
    assert d.scaler['feature_mean']==orig.scaler['feature_mean']
    assert d.scaler['target_std']==orig.scaler['target_std']

def test_nested_history_and_schedule_mask():
    _,d=common()
    for s in ('train','validation'):
        x=history_inputs(d,24,s)
        for l in LENGTHS:
            h,f,m=history_inputs(d,l,s)
            assert np.array_equal(h,x[0][:,-l:,:]) and np.array_equal(f,x[1])
            assert np.array_equal(f[:,:,:3],d.future[s]) and not f[:,:,3:].any()
            assert m.shape==(len(h),5*l+19)
        with pytest.raises(ValueError):history_inputs(d,25,s)

def test_quick_and_provenance(tmp_path):
    _,d=common();result=develop(d,quick=True)
    assert len(result['models'])==9 and len(result['paired_gains'])==12
    p=result['predictions'];assert (p.predicted>=0).all() and (p.loc[p.scheduled_active==0,'predicted']==0).all()
    assert p.groupby('model').size().nunique()==1
    assert len(result['checkpoints'])==3
    for path in SOURCES:
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(d.root/path,dst)
    for path in ('data/v14_development/trace_files_sha256.json',LOCK_FILE):
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text('{}',encoding='utf-8')
    out=save(tmp_path,result);prov=json.loads((out/'provenance.json').read_text())
    assert prov['quick_smoke'] and 'origins.csv' in prov['output_sha256'] and 'REPORT.md' in prov['output_sha256']
    with pytest.raises(FileExistsError):save(tmp_path,result)
    with pytest.raises(FileExistsError):run(tmp_path,quick=True)
