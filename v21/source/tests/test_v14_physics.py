from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from simshift_q.benchmarks.v14_physics import (raw_physics,fit_scaler,prepare,develop,save,run,destination,SOURCES,ARCHITECTURES,VARIANTS)
from test_v14_ablations import _fixture

def test_ratio_units_and_metadata_alignment():
    m=pd.DataFrame(dict(run_id=['a','b'],classical_delay_ms=[.2,.4],coherence_time_s=[.002,.004],request_memory_size=[10,20],quantum_link_length_km=[2,4]))
    ix=pd.DataFrame(dict(run_id=['b','a','b']))
    values=raw_physics(m,ix)
    assert np.allclose(values[:,:2],[-1,np.log10(.005)])
    assert np.array_equal(values[:,2:],[ [20,4],[10,2],[20,4]])
    m.loc[0,'coherence_time_s']=0
    with pytest.raises(ValueError):raw_physics(m,ix)
    with pytest.raises(ValueError):raw_physics(m,pd.DataFrame({'run_id':['unknown']}))

def test_scaler_train_only_and_constant_features():
    train=np.array([[1.,2.,3.,4.],[3.,4.,3.,8.]])
    s=fit_scaler(train)
    assert s['mean']==[2.,3.,3.,6.] and s['std']==[1.,1.,1.,2.]
    assert s['fit_split']=='train'

def test_fixture_preserves_history_schedule_and_train_scaling():
    d=_fixture(Path(__file__).resolve().parents[1]);inputs,s=prepare(d)
    for split in ('train','validation'):
        p=inputs[split]['timing_ratios'];full=inputs[split]['full']
        assert p.matrix.shape==full.matrix.shape
        assert np.array_equal(p.matrix[:,:95],full.matrix[:,:95])
        assert np.array_equal(p.future[:,:,:3],full.future[:,:,:3])
        assert np.array_equal(p.matrix[:,95:],p.future[:,0,3:])
        raw=raw_physics(d.manifests[split],d.indexes[split]);assert np.allclose(p.matrix[:,95:],(raw-s['mean'])/s['std'])
    assert np.allclose(s['mean'],raw_physics(d.manifests['train'],d.indexes['train']).mean(0))

def test_quick_fixture_and_saved_outputs(tmp_path):
    import shutil,json
    root=Path(__file__).resolve().parents[1];result=develop(_fixture(root),quick=True)
    assert len(result['models'])==12 and len(result['paired_gains'])==18
    assert set(result['scores'].model)=={f'{a}__{v}' for a in ARCHITECTURES for v in VARIANTS}
    p=result['predictions'];assert (p.predicted>=0).all() and (p.loc[p.scheduled_active==0,'predicted']==0).all()
    for path in SOURCES:
        dest=tmp_path/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,dest)
    for path in ('data/v14_development/trace_files_sha256.json','results/benchmarks/v14_generation_lock/lock.json'):
        dest=tmp_path/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text('{}',encoding='utf-8')
    out=save(tmp_path,result);prov=json.loads((out/'provenance.json').read_text())
    assert prov['quick_smoke'] and 'physics_scaler.json' in prov['output_sha256']
    assert len(list((out/'models').iterdir()))==12 and (out/'REPORT.md').exists()
    with pytest.raises(FileExistsError):save(tmp_path,result)
    with pytest.raises(FileExistsError):run(tmp_path,quick=True)
