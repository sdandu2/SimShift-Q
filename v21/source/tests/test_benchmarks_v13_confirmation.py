"""Prospective runner regression tests: frozen boundaries, inputs, pairing, integrity."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from simshift_q.benchmarks.v12 import hash_file
from simshift_q.benchmarks.v13_confirmation import (
    DATA_DIR, RUNNER_LOCK, EXPECTED_PLAN_SHA256, _feature_trace,
    _test_exists, family_paired_comparison, verify_manifest, verify_traces,
    seal_runner, verify_runner,
)


def test_known_delay_and_v9_feature_parity():
    root=Path(__file__).resolve().parents[1]
    manifest=pd.read_csv(root/'data/processed/dataset_v9_coherence_aware/train_run_manifest.csv')
    row=manifest.iloc[0]
    trace=pd.read_csv(root/row.raw_csv)
    spec={'coherence_time_s':float(row.coherence_time_s),
          'classical_delay_ms':float(row.classical_delay_ms),
          'config':{'simulation':{'request_start_ms':int(row.request_start_ms),
                   'request_end_ms':int(row.request_end_ms),
                   'request_memory_size':int(row.request_memory_size),
                   'quantum_link_length_km':float(row.quantum_link_length_km)}}}
    enriched=_feature_trace(trace,spec)
    import yaml
    required=yaml.safe_load((root/'configs/coherence_v9.yaml').read_text())['forecasting']['input_columns']
    assert len(set(required)-set(enriched))==0
    assert np.allclose(enriched.classical_delay_ms_known,row.classical_delay_ms)
    assert np.allclose(enriched.log10_coherence_ms_known,np.log10(float(row.coherence_time_s)*1000))
    assert np.allclose(enriched.request_memory_size_known,row.request_memory_size)
    assert np.allclose(enriched.quantum_link_length_km_known,row.quantum_link_length_km)


def test_reject_premature_data(tmp_path):
    specs=[{'run_id':'v13_test_1'}]
    assert not _test_exists(tmp_path,specs)
    raw=tmp_path/'data/raw/v13_test_1.csv'
    raw.parent.mkdir(parents=True);raw.write_text('test outcome')
    assert _test_exists(tmp_path,specs)


def test_manifest_exact_plan_and_input_path():
    specs=[{'run_id':'a','scenario_id':'a','seed':27000,'split':'test','cohort':'joint_shift',
            'regime':'coherence_shift','classical_delay_ms':.175,'coherence_time_s':.002,
            'request_start_ms':80,'request_end_ms':210,'request_memory_size':4,
            'quantum_link_length_km':2.75,'config':{'mock':'not copied'}}]
    record={k:v for k,v in specs[0].items() if k!='config'}
    record.update({'raw_csv':(DATA_DIR/'features/a.csv').as_posix(),
        'raw_metadata_json':'data/raw/a.json','n_bins':50,'total_delivered_pairs':10,
        'simulator_version':'fixture'})
    df=pd.DataFrame([record])
    verify_manifest(df,specs)
    invalid=df.copy();invalid['raw_csv']='data/processed/other.csv'
    with pytest.raises(AssertionError,match='paths'):
        verify_manifest(invalid,specs)
    invalid=df.copy();invalid['request_memory_size']=7
    with pytest.raises(AssertionError,match='request_memory_size'):
        verify_manifest(invalid,specs)


def test_bootstrap_resamples_families_not_windows():
    rows=[]
    for seed in (27000,27001,27002):
        for condition in range(12):
            for name in ('a','b'):
                rows.append({'run_id':f'{seed}_{condition}','seed':seed,'cohort':'joint_shift',
                             'model':name,'mae':1.0 if name=='a' else 1.6})
    scores=pd.DataFrame(rows)
    gain=family_paired_comparison(scores,candidate='a',reference='b',samples=500)
    assert gain['scenario_families']==3
    assert gain['gain_mae']==pytest.approx(.6)
    assert gain['ci_lower_95']==pytest.approx(.6)
    assert gain['scenario_family_win_fraction']==1.
    missing=scores.loc[~((scores.seed==27000)&(scores.run_id=='27000_3'))]
    with pytest.raises(ValueError,match='12 conditions'):
        family_paired_comparison(missing,candidate='a',reference='b')


def test_frozen_plan_constant():
    assert EXPECTED_PLAN_SHA256=='360e13a9e35a332f88897234425ac28d4d224cd3316b141582a7bae79074438d'


def test_absent_lock_fails(tmp_path):
    with pytest.raises((FileNotFoundError,AssertionError)):
        verify_runner(tmp_path)


def test_integrity_lock_and_feature_data(tmp_path,monkeypatch):
    # Mock out historical freeze and plan validation; focus on hash enforcement.
    import simshift_q.benchmarks.v13_confirmation as mod
    freeze_dir=tmp_path/'results/benchmarks/v13_frozen'
    freeze_dir.mkdir(parents=True)
    (freeze_dir/'freeze.json').write_text('freeze example')
    monkeypatch.setattr(mod,'verify_v13',lambda root: {'scenario_plan_sha256':EXPECTED_PLAN_SHA256})
    monkeypatch.setattr(mod,'_specs',lambda root: [{'run_id':'example','seed':27000}])
    for path in mod.RUNNER_SOURCES:
        target=tmp_path/path;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text('locked source')
    lock=seal_runner(tmp_path)
    assert verify_runner(tmp_path)['scenario_plan_sha256']==EXPECTED_PLAN_SHA256
    with pytest.raises(FileExistsError): seal_runner(tmp_path)
    source=tmp_path/mod.RUNNER_SOURCES[0]
    source.write_text('drift')
    with pytest.raises(AssertionError,match='source drift'):
        verify_runner(tmp_path)
    source.write_text('locked source')
    assert verify_runner(tmp_path)
    # Verify a trace-file ledger failure even when the manifest is present.
    manifest=pd.DataFrame([{'run_id':'example'}]);dest=tmp_path/DATA_DIR
    dest.mkdir(parents=True)
    (dest/'test_run_manifest.csv').write_text('run_id,raw_csv,raw_metadata_json\nexample,data/v13_confirmation/features/example.csv,data/raw/example.json\n')
    (dest/'trace_files_sha256.json').write_text(json.dumps({}))
    monkeypatch.setattr(mod,'verify_manifest',lambda manifest,specs: None)
    with pytest.raises(AssertionError,match='trace file'):
        verify_traces(tmp_path)
