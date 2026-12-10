import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('v16freeze',Path(__file__).resolve().parents[1]/'scripts/freeze_v16_reference.py');F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F)

def test_policy_fixed():
    s=F.SELECTION
    assert s['point']=='adjacency_free_guarded' and s['guard_history_mean_max']==1 and s['anchor_weight']==.5
    assert s['training_seeds']==[31,43,73] and s['no_refit'] and s['risk_min_active_bins']==2

def test_hash_and_inventory(tmp_path):
    p=tmp_path/'a';p.write_text('original');ledger={};F.add(tmp_path,ledger,'a');F.check_snapshot(tmp_path,ledger)
    p.write_text('changed')
    with pytest.raises(ValueError,match='corruption'):F.check_snapshot(tmp_path,ledger)
    p.write_text('original');(tmp_path/'extra').touch()
    with pytest.raises(ValueError,match='inventory'):F.check_snapshot(tmp_path,ledger)

def test_path_safety(tmp_path):
    for bad in ('../x','/x','C:/x','a\\b'):
        with pytest.raises(ValueError):F.checked(tmp_path,bad)

def test_thresholds(tmp_path):
    d=tmp_path/F.BASE/F.STAGES['e3'][0];d.mkdir(parents=True);p=d/'risk_operating_points.csv'
    rows=['training_seed,model,policy,topology,threshold']
    for seed in F.SEEDS:
        for m in F.MODES:
            for policy,v in [('fixed_0p5',.5),('inrange_fpr_0.01',.8),('inrange_fpr_0.05',.2)]:rows.append(f'{seed},{m},{policy},all,{v}')
    p.write_text('\n'.join(rows));assert len(F.thresholds(tmp_path))==18
    p.write_text('\n'.join(rows+[f'31,graph_transformer,fixed_0p5,all,0.6']))
    with pytest.raises(ValueError,match='Inconsistent'):F.thresholds(tmp_path)

def test_atomic_freeze_and_no_overwrite(tmp_path,monkeypatch):
    (tmp_path/'a').write_text('x');ledger={'a':F.sha(tmp_path/'a')}
    monkeypatch.setattr(F,'gather',lambda root:ledger);monkeypatch.setattr(F,'thresholds',lambda root:{'mock':.5})
    lock=F.freeze(tmp_path,ledger);assert lock['files']==ledger
    with pytest.raises(FileExistsError):F.freeze(tmp_path,ledger)
    (tmp_path/F.DEST/'snapshot/a').write_text('bad')
    with pytest.raises(ValueError,match='corruption'):F.verify(tmp_path)
