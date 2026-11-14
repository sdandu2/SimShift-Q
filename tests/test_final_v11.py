"""Pre-run checks for Notebook 15 paired evaluation and data isolation."""
import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from simshift_q.data.final_v11 import make_final_specs, audit_final_specs, audit_final_manifest
from simshift_q.evaluation.final_v11 import (
    paired_improvements, clustered_gain_intervals, check_predictions, score_phases)

ROOT = Path(__file__).resolve().parents[1]


def _plan(n=3):
    base = yaml.safe_load((ROOT/'configs/pilot.yaml').read_text())
    v9 = yaml.safe_load((ROOT/'configs/coherence_v9.yaml').read_text())
    cfg = yaml.safe_load((ROOT/'configs/final_v11.yaml').read_text())
    cfg['test']['n_scenarios'] = n
    return base,v9,cfg


def test_final_grid_and_scenario_pairing():
    base,v9,cfg=_plan()
    specs=make_final_specs(base,v9,cfg,prohibited_seeds={14000,17000})
    assert len(specs)==3*3*5
    assert len({s['seed'] for s in specs})==3
    assert set(s['split'] for s in specs)=={'test'}
    audit_final_specs(specs,cfg)
    manifest=pd.DataFrame([{k:v for k,v in s.items() if k!='config'} for s in specs])
    audit_final_manifest(manifest,cfg)


def test_previous_seed_or_missing_pair_rejected():
    base,v9,cfg=_plan()
    with pytest.raises(AssertionError):
        make_final_specs(base,v9,cfg,prohibited_seeds={19001})
    specs=make_final_specs(base,v9,cfg)
    with pytest.raises(AssertionError):
        audit_final_specs(specs[:-1],cfg)
    manifest=pd.DataFrame([{k:v for k,v in s.items() if k!='config'} for s in specs])
    with pytest.raises(AssertionError):
        audit_final_manifest(manifest.iloc[:-1],cfg)


def _scores():
    rows=[]
    for seed in [901,902,903,904]:
        for d in [0.1,0.5]:
            for c in [0.002,0.01]:
                run=f'{seed}_{d}_{c}'
                for model,mae in [('candidate',1.),('baseline',2.+.1*(seed-900))]:
                    rows.append(dict(run_id=run,seed=seed,classical_delay_ms=d,
                        coherence_time_s=c,model=model,mae=mae,mae_active=mae+.1))
    return pd.DataFrame(rows)


def test_paired_scenario_cluster_bootstrap():
    p=paired_improvements(_scores(),candidate='candidate',baseline='baseline')
    result=clustered_gain_intervals(p,reps=500)
    overall=result[result.group=='overall'].iloc[0]
    assert overall.n_scenarios==4
    assert overall.mean_mae_improvement>1
    assert overall.low_95>0
    assert len(result[result.group=='condition'])==4
    assert overall.scenario_win_rate==1


def test_incomplete_model_or_scenario_grid_rejected():
    s=_scores()
    with pytest.raises(AssertionError):
        paired_improvements(s.drop(s[s.model=='baseline'].index[0]),candidate='candidate',baseline='baseline')
    p=paired_improvements(s,candidate='candidate',baseline='baseline')
    with pytest.raises(AssertionError):
        clustered_gain_intervals(p.iloc[:-1],reps=100)


def test_nonphysical_forecasts_fail():
    y=np.array([[1.,0.],[0.,1.]])
    active=np.array([[1.,0.],[0.,1.]])
    check_predictions({'good':y.copy()},y,active)
    with pytest.raises(AssertionError):
        check_predictions({'bad':np.array([[1.,0.2],[0.,1.]])},y,active)
    with pytest.raises(AssertionError):
        check_predictions({'negative':-y},y,active)


def test_phase_outputs_use_one_run_mean_per_phase():
    # One observation per run/phase, irrespective of the number of overlapping windows.
    truth=np.zeros((2,2))
    pred={'model':np.ones((2,2))}
    index=pd.DataFrame({'run_id':['r','r'],'forecast_origin_bin':[15,16]})
    manifest=pd.DataFrame({'run_id':['r'],'request_start_ms':[95.],'request_end_ms':[200.]})
    phases=score_phases(truth,pred,index,manifest,horizon=2,time_bin_ms=5.)
    assert (phases.mae==1).all()
    assert phases.run_id.nunique()==1
