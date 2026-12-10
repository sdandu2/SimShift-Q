"""Exercise the sealed collector using synthetic inputs, never held-out data."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_v17_frozen_evaluation as B

@pytest.fixture
def stub_inputs(monkeypatch):
    def run_id(path):
        return Path(path).parent.name + '/' + Path(path).stem
    monkeypatch.setattr(B.pd, 'read_csv', lambda path: pd.DataFrame({'run_id': [run_id(path)]}))
    monkeypatch.setattr(B.F, 'read', lambda path: {'seed': int(Path(path).stem.split('_')[0]), 'run_id': run_id(path)})
    monkeypatch.setattr(B.A, 'config', lambda *args: {})
    monkeypatch.setattr(B.A.D.D1, 'check_run', lambda *args: None)
    monkeypatch.setattr(B.E, 'windows', lambda *args: tuple(np.zeros((len(B.E.ORIGINS), 1)) for _ in range(6)))

@pytest.mark.parametrize('smoke,expected', [(False,37440),(True,2520)])
def test_production_collector_accepts_matched_inventory(tmp_path, stub_inputs, smoke, expected):
    data = B.collect(B.ROOT, tmp_path, {'families': B.A.families(smoke), 'smoke': smoke})
    assert len(data[-1]) == expected

@pytest.mark.parametrize('defect,message', [('wrong_topology','Primary matching differs'), ('empty_primary','Window inventory differs'), ('missing_family','Window inventory differs'), ('duplicate_run','Window inventory differs')])
def test_production_collector_rejects_bad_inventory(tmp_path, stub_inputs, defect, message):
    families = B.A.families(False)
    if defect == 'wrong_topology':
        families[0]['topology'] = families[1]['topology']
    elif defect == 'empty_primary':
        families = [f for f in families if f['cohort'] != B.A.PRIMARY]
    elif defect == 'missing_family':
        families.pop(0)
    else:
        families[0] = dict(families[1])
    with pytest.raises(ValueError, match=message):
        B.collect(B.ROOT, tmp_path, {'families': families, 'smoke': False})
