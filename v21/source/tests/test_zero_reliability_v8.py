"""Notebook 12 design, causal history gate and paired-evaluation invariants."""
import numpy as np
import pandas as pd
import pytest
import yaml

from simshift_q.data.zero_reliability_v8 import make_zero_reliability_specs
from simshift_q.evaluation.zero_reliability_v8 import (policy_forecasts, select_zero_policy,
    score_alerts_by_run, detection_rates, paired_policy_bootstrap)


def design_and_base():
    from pathlib import Path
    project=Path(__file__).resolve().parents[1]
    cfg=yaml.safe_load((project/'configs'/'zero_reliability_v8.yaml').read_text())
    base=yaml.safe_load((project/'configs'/'pilot.yaml').read_text())
    cfg['validation']['n_scenarios']=2
    cfg['confirmation']['n_scenarios']=2
    return base,cfg


def test_disjoint_paired_cohorts():
    base,cfg=design_and_base()
    a,b=make_zero_reliability_specs(base,cfg,banned_seeds={7,31,11000})
    assert len(a)==2*len(cfg['coherence_times_s'])*len(cfg['signaling_delays_ms'])
    assert len(b)==len(a)
    assert not ({s['seed'] for s in a} & {s['seed'] for s in b})
    assert all(s['split']=='validation' for s in a)
    assert all(s['split']=='confirmation' for s in b)


def test_overlap_rejected():
    base,cfg=design_and_base()
    cfg['confirmation']['first_seed']=cfg['validation']['first_seed']
    with pytest.raises(ValueError):
        make_zero_reliability_specs(base,cfg)
    cfg['confirmation']['first_seed']=13000
    with pytest.raises(ValueError):
        make_zero_reliability_specs(base,cfg,banned_seeds={13000})


def test_causal_warning_and_no_gate():
    scaler=dict(input_columns=['new_delivered_pairs','scheduled_request_active'],
                feature_mean=[0.0,0.0],feature_std=[1.0,1.0])
    X=np.array([[[0,1],[0,1],[0,1],[0,1]],[[0,1],[1,1],[0,1],[0,1]]],float)
    F=np.zeros((2,3,3),float);F[:,:,0]=np.array([[1,1,0],[1,1,1]])
    frozen=np.full((2,3),4.0)
    unchanged,none_alerts=policy_forecasts(X,F,scaler,frozen,'none')
    selected,alerts=policy_forecasts(X,F,scaler,frozen,'last_4_active_zeros')
    assert np.array_equal(unchanged,frozen)
    assert not none_alerts.any()
    assert alerts.tolist()==[True,False]
    assert selected[0].tolist()==[0,0,4]
    assert selected[1].tolist()==[4,4,4]
    frozen[0,0]=7.0
    assert selected[0,0]==0 and unchanged[0,0]==4


def test_invalid_policy_rejected():
    X=np.zeros((2,4,2));F=np.zeros((2,5,3));frozen=np.zeros((2,5))
    with pytest.raises(ValueError):
        policy_forecasts(X,F,{},frozen,'last_future_zeros')


def test_select_only_matching_validation_runs():
    rows=[]
    for run, delay in [('a',0.1),('b',0.1),('c',0.3),('d',0.3)]:
        for p in ('none','last_4_active_zeros'):
            rows.append(dict(run_id=run,policy=p,classical_delay_ms=delay,
                             coherence_time_s=0.001,mae=1.0 if p=='none' else 0.5))
    table,best=select_zero_policy(pd.DataFrame(rows))
    assert best['policy']=='last_4_active_zeros'
    frame=pd.DataFrame(rows)
    with pytest.raises(ValueError):
        select_zero_policy(frame.iloc[:-1])


def test_detection_latency_and_false_alarm():
    idx=pd.DataFrame(dict(run_id=['failed']*3+['healthy']*3,
                          forecast_origin_bin=[20,21,22,20,21,22]))
    manifest=pd.DataFrame(dict(run_id=['failed','healthy'],seed=[1,2],
      classical_delay_ms=[0.3,0.3],coherence_time_s=[.001,.005],
      request_start_ms=[80,80],total_delivered_pairs=[0,5]))
    alerts=np.array([False,True,True,False,True,False])
    F=np.ones((6,5))
    by_run=score_alerts_by_run(idx,manifest,alerts,F,bin_ms=5)
    assert by_run.loc[by_run.run_id=='failed','delay_from_start_ms'].iloc[0]==20
    assert by_run.ever_alerted.sum()==2
    rates=detection_rates(by_run)
    assert np.isnan(rates.loc[rates.coherence_time_s==.001,'false_alarm_rate'].iloc[0])
    assert rates.loc[rates.coherence_time_s==.005,'false_alarm_rate'].iloc[0]==1


def test_cluster_bootstrap_and_missing_pair_rejected():
    rows=[]
    for seed in [1,2,3]:
        for coh in [.001,.005]:
            run=f'{seed}-{coh}'
            for model,mae in [('selected_zero_policy',.5),('schedule_gated_average',1.)]:
                rows.append(dict(run_id=run,seed=seed,classical_delay_ms=.3,
                                 coherence_time_s=coh,model=model,mae=mae))
    frame=pd.DataFrame(rows)
    a=paired_policy_bootstrap(frame,repetitions=100,seed=31)
    assert len(a)==2 and np.allclose(a.mean_mae_improvement,.5)
    with pytest.raises(ValueError):
        paired_policy_bootstrap(frame.iloc[:-1],repetitions=100)
