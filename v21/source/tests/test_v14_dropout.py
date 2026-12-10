from pathlib import Path
import numpy as np
import pytest
from simshift_q.benchmarks.v14_ablations import ablate_features
from simshift_q.benchmarks.v14_dropout import mask_training,develop,ARCHITECTURES,POLICIES,destination,run
from test_v14_ablations import _fixture

def test_mask_preserves_history_and_schedule_and_is_reproducible():
    rng=np.random.default_rng(7);h=rng.normal(size=(11,16,5)).astype('float32');f=rng.normal(size=(11,5,7)).astype('float32');f[:,:,3:]=f[:,0:1,3:]
    full=ablate_features(h,f,'full');m,mask=mask_training(full);again,mask2=mask_training(full)
    assert mask.sum()==5 and np.array_equal(mask,mask2)
    assert np.array_equal(m.history,h) and np.array_equal(m.future[:,:,:3],f[:,:,:3])
    assert np.array_equal(m.future[~mask],f[~mask]) and np.all(m.future[mask,:,3:]==0)
    assert np.array_equal(m.matrix[:,:95],full.matrix[:,:95])
    assert np.array_equal(m.matrix[:,95:],m.future[:,0,3:])
    assert np.array_equal(full.future,f) and np.array_equal(again.matrix,m.matrix)

def test_dropout_quick_fixture_matched_policies():
    root=Path(__file__).resolve().parents[1];r=develop(_fixture(root),quick=True)
    assert len(r['models'])==9 and len(r['checkpoints'])==3
    assert set(r['scores'].model)=={f'{a}__{p}' for a in ARCHITECTURES for p in POLICIES}
    assert len(r['paired_gains'])==24
    assert r['training_mask'].configuration_masked.mean()==.5
    p=r['predictions']; assert (p.predicted>=0).all();assert (p.loc[p.scheduled_active==0,'predicted']==0).all()
    assert set(r['checkpoints'].selection_cohort)=={'validation_in_range'}

def test_refuse_existing_results_before_reading_data(tmp_path):
    destination(tmp_path,False).mkdir(parents=True)
    with pytest.raises(FileExistsError):run(tmp_path)


def test_save_fixture_outputs(tmp_path):
    import json,shutil
    from simshift_q.benchmarks.v14_dropout import save
    root=Path(__file__).resolve().parents[1]; r=develop(_fixture(root),quick=True)
    for path in ('configs/v14_matched_development.yaml','configs/v14_feature_ablations.yaml','src/simshift_q/benchmarks/v14_matched.py','src/simshift_q/benchmarks/v14_ablations.py','src/simshift_q/benchmarks/v14_dropout.py','src/simshift_q/benchmarks/v13.py','scripts/run_v14_dropout.py'):
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/path,dst)
    for path in ('data/v14_development/trace_files_sha256.json','results/benchmarks/v14_generation_lock/lock.json'):
        dst=tmp_path/path;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text('{}',encoding='utf-8')
    out=save(tmp_path,r)
    assert (out/'REPORT.md').exists() and len(list((out/'models').iterdir()))==9
    assert (out/'training_mask.csv').exists() and (out/'paired_gains.csv').exists()
    assert json.loads((out/'provenance.json').read_text())['quick_smoke'] is True
    with pytest.raises(FileExistsError):save(tmp_path,r)
