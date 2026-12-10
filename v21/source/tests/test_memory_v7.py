"""Coherence sweep pairing, causal warning and matched bootstrap tests."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from simshift_q.data.memory_v7 import make_coherence_sweep, audit_coherence_sweep
from simshift_q.evaluation.memory_v7 import (causal_zero_alert, zero_gate_predictions,
    zero_detection_by_run, matched_bootstrap, sweep_summary)


def example_design():
    return dict(experiment_prefix='test_mem_v7',first_seed=11000,n_scenarios=3,
        design_seed=31,coherence_times_s=[.001,.002,.01,10.],
        signaling_delays_ms=[.1,.3,.5],request_start_ms=[70,90],
        request_end_ms=[190,210],min_request_duration_ms=70,
        request_memory_size=[3,6],quantum_link_length_km=[1.,2.])


def test_plan_paired_and_distinct():
    specs=make_coherence_sweep({'simulation':{}}, example_design(),banned_seeds={7000,9000,10000})
    assert len(specs)==36
    assert len({s['run_id'] for s in specs})==36
    for seed in range(11000,11003):
        a=[s for s in specs if s['seed']==seed]
        assert len({s['request_start_ms'] for s in a})==1
        assert len({s['quantum_link_length_km'] for s in a})==1
        assert len(a)==12
        assert all(s['config']['simulation']['audit_expirations'] for s in a)


def test_overlapping_seed_refused():
    with pytest.raises(ValueError, match='overlap'):
        make_coherence_sweep({'simulation':{}},example_design(),banned_seeds=[11001])


def test_pairing_modified_scenario_refused():
    specs=make_coherence_sweep({'simulation':{}},example_design())
    specs=deepcopy(specs);specs[-1]['request_memory_size']=99
    with pytest.raises(AssertionError,match='Paired scenario'):
        audit_coherence_sweep(specs,example_design())


def test_invalid_duplicates_refused():
    d=example_design();d['coherence_times_s']=[.001,.001,10.]
    with pytest.raises(ValueError,match='distinct'):
        make_coherence_sweep({'simulation':{}},d)


def toy_scaler():
    return dict(input_columns=['new_delivered_pairs','scheduled_request_active'],
        feature_mean=[3.,.5],feature_std=[2.,.5])


def sample_X(delivery,active):
    x=np.empty((len(delivery),len(delivery[0]),2),dtype=float)
    x[:,:,0]=(np.asarray(delivery)-3.)/2.
    x[:,:,1]=(np.asarray(active)-.5)/.5
    return x


def test_detector_causal_and_active_only():
    X=sample_X([[4,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0]],
               [[1,1,1,1,1], [0,0,1,1,1], [1,1,1,1,1]])
    flags=causal_zero_alert(X,toy_scaler(),consecutive_active_bins=4)
    assert flags.tolist()==[True,False,True]
    assert causal_zero_alert(X,toy_scaler(),consecutive_active_bins=5).tolist()==[False,False,True]
    with pytest.raises(ValueError):causal_zero_alert(X,toy_scaler(),consecutive_active_bins=6)


def test_gate_only_acts_on_historical_alert_and_future_active():
    pred=np.array([[3.,3.,3.],[4.,4.,4.]])
    active=np.array([[1,0,1],[1,1,1]])
    got=zero_gate_predictions(pred,np.array([True,False]),active)
    assert np.array_equal(got,[[0,3,0],[4,4,4]])
    assert np.array_equal(pred,[[3,3,3],[4,4,4]])


def test_detection_retrospective_label_not_leaked():
    idx=pd.DataFrame(dict(run_id=['a','a','b','b'],forecast_origin_bin=[5,6,5,6]))
    manifest=pd.DataFrame(dict(run_id=['a','b'],seed=[10,11],classical_delay_ms=[.1,.3],
        coherence_time_s=[.001,.01],total_delivered_pairs=[0,20]))
    f=np.ones((4,5)); alarm=np.array([True,True,False,True])
    det=zero_detection_by_run(idx,manifest,alarm,f)
    assert det.is_zero_throughput.tolist()==[True,False]
    assert det.ever_alerted.tolist()==[True,True]
    assert det.first_alert_origin_bin.tolist()==[5,6]


def test_summary_and_bootstrap():
    scores=[]
    for seed in range(5):
        for delay in (.1,.3):
            for coh in (.001,.002,10.):
                rid=f'{seed}_{delay}_{coh}'
                for name,value in [('selected_model',1.),('schedule_gated_average',2.)]:
                    scores.append(dict(run_id=rid,seed=seed,classical_delay_ms=delay,
                        coherence_time_s=coh,model=name,mae=value))
    b=matched_bootstrap(pd.DataFrame(scores),repetitions=200)
    assert len(b)==6 and np.allclose(b.mean_mae_improvement,1.)
    assert np.allclose(b.win_rate,1.)
    df=pd.DataFrame(dict(run_id=['a','b'],classical_delay_ms=[.1,.1],
        coherence_time_s=[.001,.001],total_delivered_pairs=[0,3],expiration_events=[5,7]))
    result=sweep_summary(df)
    assert result.iloc[0].zero_run_fraction==.5
