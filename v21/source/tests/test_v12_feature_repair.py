"""Regression tests for the post-freeze V12 known-covariate repair."""
from pathlib import Path
import csv

import pandas as pd
import pytest

from simshift_q.benchmarks.v12 import V9_SCALER
from simshift_q.data.robustness import with_delay_feature
from scripts.repair_v12_delay_feature import inspect_csv, append_delay_atomically


def _sample(path: Path):
    path.write_text('run_id,bin_index,new_delivered_pairs,log10_coherence_ms_known\n'
                    'demo_seed25000,1,3,0.6\n'
                    'demo_seed25000,2,0,0.6\n',encoding='utf-8')


def test_missing_delay_is_appended_without_changing_delivery_counts(tmp_path):
    path=tmp_path/'trace.csv'
    _sample(path)
    missing,fields,rows=inspect_csv(path,run_id='demo_seed25000',n_bins=2,
        delay_ms=.35, required_fields={'new_delivered_pairs','log10_coherence_ms_known',
                                        'classical_delay_ms_known'})
    assert missing
    append_delay_atomically(path,fields,rows,.35)
    absent,cols,after=inspect_csv(path,run_id='demo_seed25000',n_bins=2,
        delay_ms=.35, required_fields={'new_delivered_pairs','log10_coherence_ms_known',
                                        'classical_delay_ms_known'})
    assert not absent
    assert cols==fields+['classical_delay_ms_known']
    assert [a['new_delivered_pairs'] for a in after]==['3','0']
    assert [float(a['classical_delay_ms_known']) for a in after]==[.35,.35]
    assert float(after[0]['classical_delay_ms_known'])==with_delay_feature(pd.DataFrame({'a':[1]}),.35).iloc[0]['classical_delay_ms_known']


def test_disallows_wrong_run_id_or_conflicting_known_delay(tmp_path):
    path=tmp_path/'trace.csv'; _sample(path)
    with pytest.raises(ValueError,match='mismatched'):
        inspect_csv(path,run_id='other',n_bins=2,delay_ms=.35,
                    required_fields={'new_delivered_pairs','classical_delay_ms_known'})
    missing,fields,rows=inspect_csv(path,run_id='demo_seed25000',n_bins=2,
        delay_ms=.35,required_fields={'new_delivered_pairs','classical_delay_ms_known'})
    append_delay_atomically(path,fields,rows,.35)
    with pytest.raises(ValueError,match='conflicting'):
        inspect_csv(path,run_id='demo_seed25000',n_bins=2,delay_ms=.65,
                    required_fields={'new_delivered_pairs','classical_delay_ms_known'})


def test_missing_other_features_not_patched(tmp_path):
    path=tmp_path/'trace.csv';_sample(path)
    with pytest.raises(ValueError,match='Unexpected missing features'):
        inspect_csv(path,run_id='demo_seed25000',n_bins=2,delay_ms=.35,
                    required_fields={'not_in_trace','classical_delay_ms_known'})
