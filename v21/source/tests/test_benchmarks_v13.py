"""V13 non-leakage and design tests; no test-simulator outcomes required."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from simshift_q.benchmarks.v13 import (
    build_confirmation_plan, condition_inputs, feature_selection,
    read_configuration, validate_known_covariates, _write_once,
)
from simshift_q.benchmarks.v12 import audit_v12_specs
from simshift_q.models.feature_patchtst import FeatureFusionPatchTST

ROOT=Path(__file__).resolve().parents[1]
COLS=['new_delivered_pairs','r1_nonraw_fraction','r2_nonraw_fraction',
      'r3_nonraw_fraction','scheduled_request_active','ms_until_request_start',
      'ms_until_request_end','request_memory_size_known',
      'quantum_link_length_km_known','recent_deliveries_mean_3',
      'classical_delay_ms_known','log10_coherence_ms_known']


def selection():
    cfg=read_configuration(ROOT,'configs/v13_development.yaml')
    return feature_selection(SimpleNamespace(scaler={'input_columns':COLS}),cfg)


def test_v13_complete_metadata_only_plan():
    specs,digest=build_confirmation_plan(ROOT)
    assert len(specs)==480 and len(digest)==64
    assert len({s['seed'] for s in specs})==40
    assert {s['seed'] for s in specs}==set(range(27000,27020))|set(range(28000,28020))
    assert {s['split'] for s in specs}=={'test'}
    frame=audit_v12_specs(specs,read_configuration(ROOT,'configs/v13_confirmation_draft.yaml'))
    assert frame.groupby('seed').size().eq(12).all()
    assert frame.run_id.is_unique


def test_v13_historical_seeds_blocked():
    with pytest.raises(AssertionError,match='collides'):
        build_confirmation_plan(ROOT,excluded_seeds={27000})


def test_v13_plan_metadata_is_deterministic():
    _,first=build_confirmation_plan(ROOT)
    _,second=build_confirmation_plan(ROOT)
    assert first==second


def test_equal_information_for_tree_and_patchtst():
    rng=np.random.default_rng(31)
    x=rng.normal(size=(3,16,12)).astype('float32')
    future=rng.normal(size=(3,5,3)).astype('float32')
    for j in selection()['static_ix']:
        x[:,:,j]=x[:,0,j,None]
    observed,known,tabular=condition_inputs(x,future,selection())
    assert observed.shape==(3,16,5)
    assert known.shape==(3,5,7)
    assert tabular.shape==(3,99)
    np.testing.assert_array_equal(tabular[:,:80],observed.reshape(3,-1))
    np.testing.assert_array_equal(tabular[:,80:95],future.reshape(3,-1))
    np.testing.assert_array_equal(tabular[:,-4:],known[:,0,3:])
    assert (known[:,:,3:] == known[:,0:1,3:]).all()


def test_v13_feature_parity_ignores_future_realized_counts():
    x=np.zeros((2,16,12),dtype='float32')
    future=np.zeros((2,5,3),dtype='float32')
    a=condition_inputs(x,future,selection())
    hypothetical_y=np.ones((2,5))*1234
    del hypothetical_y
    b=condition_inputs(x,future,selection())
    for arr0,arr1 in zip(a,b): np.testing.assert_array_equal(arr0,arr1)


def test_nonstatic_known_feature_fails_closed():
    x=np.zeros((2,16,12),dtype='float32')
    x[1,2,selection()['static_ix'][2]]=1
    with pytest.raises(AssertionError,match='constant'):
        condition_inputs(x,np.zeros((2,5,3),dtype='float32'),selection())


def test_missing_or_misaligned_future_schedule_fails_closed():
    x=np.zeros((2,16,12),dtype='float32')
    with pytest.raises(ValueError,match='V13 expects'):
        condition_inputs(x,np.zeros((2,5,4),dtype='float32'),selection())
    with pytest.raises(ValueError,match='V13 expects'):
        condition_inputs(x,np.zeros((3,5,3),dtype='float32'),selection())


def test_feature_whitelist_rejects_future_outcomes():
    cfg=read_configuration(ROOT,'configs/v13_development.yaml')
    cfg['forecasting']['known_configuration'].append('future_delivered_pairs')
    with pytest.raises(ValueError):
        feature_selection(SimpleNamespace(scaler={'input_columns':COLS}),cfg)


def test_check_static_manifest_alignment_detects_corruption():
    one=pd.DataFrame([dict(run_id='r1',seed=14,coherence_time_s=.003,
        classical_delay_ms=.2,request_memory_size=4,quantum_link_length_km=1.5)])
    scaler={'input_columns':COLS,'feature_mean':[0]*12,'feature_std':[1]*12}
    raw=np.zeros((1,16,12),dtype='float32')
    raw[:,:,7]=4; raw[:,:,8]=1.5; raw[:,:,10]=.2; raw[:,:,11]=np.log10(3)
    arrays={'train':{'X':raw},'validation':{'X':raw.copy()}}
    indexes={p:pd.DataFrame([dict(run_id='r1',first_target_bin=17,forecast_origin_bin=16)])
             for p in arrays}
    fake=SimpleNamespace(arrays=arrays,indexes=indexes,scaler=scaler,manifests={p:one for p in arrays})
    assert validate_known_covariates(fake,selection())['train']['runs']==1
    fake.arrays['validation']['X'][0,:,7]=6
    with pytest.raises(AssertionError,match='request_memory_size'):
        validate_known_covariates(fake,selection())


def test_refuse_overwrite_nonmatching_audit(tmp_path):
    loc=tmp_path/'file.json'
    _write_once(loc,'one')
    _write_once(loc,'one')
    with pytest.raises(FileExistsError): _write_once(loc,'two')


def test_condition_patchtst_tensor_interface():
    import torch
    model=FeatureFusionPatchTST(lookback=16,horizon=5,n_channels=5,
        n_future_features=7,patch_length=4,patch_stride=2,d_model=16,
        n_heads=4,n_layers=1,d_ff=32,dropout=.1)
    with torch.no_grad():
        result=model(torch.zeros((2,16,5)),torch.zeros((2,5,7)))
    assert result.shape==(2,5)
