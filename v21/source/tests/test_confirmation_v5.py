from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from simshift_q.data.confirmation_v5 import (make_confirmation_specs, audit_confirmation_specs,
    make_frozen_test_windows, audit_schedule_zeros)
from simshift_q.evaluation.confirmation_v5 import (macro_validation_selection,
    lock_selection, paired_run_deltas, clustered_intervals)


def design():
    return dict(experiment_prefix='test_v5',first_seed=9000,n_scenarios=3,design_seed=31,
        test_delays_ms=[0.1,0.3,0.5],request_start_ms=[70,90],request_end_ms=[190,230],
        min_request_duration_ms=70,request_memory_size=[3,6],quantum_link_length_km=[1.,2.])


def test_scenarios_paired_and_new():
    specs=make_confirmation_specs({'simulation':{'coherence_time_s':10}},design(),prohibited_seeds=[6000,6500,7000])
    assert len(specs)==9
    assert len({s['run_id'] for s in specs})==9
    for seed in (9000,9001,9002):
        group=[s for s in specs if s['seed']==seed]
        assert len({s['request_start_ms'] for s in group})==1
        assert len({s['request_end_ms'] for s in group})==1
        assert {s['classical_delay_ms'] for s in group}=={.1,.3,.5}


def test_refuse_overlap_with_old_seeds():
    with pytest.raises(ValueError,match='overlap'):
        make_confirmation_specs({'simulation':{'coherence_time_s':10}},design(),prohibited_seeds=[9002])


def test_changed_matched_parameter_detected():
    specs=make_confirmation_specs({'simulation':{'coherence_time_s':10}},design())
    bad=deepcopy(specs);bad[1]['quantum_link_length_km'] +=1
    with pytest.raises(AssertionError,match='Paired'):
        audit_confirmation_specs(bad,expected_delays=[.1,.3,.5],expected_n=3)


def test_validation_selection_macro_balances_delays():
    rows=[]
    for model,a,b in [('A',1.,5.),('B',2.,2.)]:
        for delay,val in [(0.1,a),(.2,b),(.4,b)]:
            for run in (1,2):
                rows.append(dict(model=model,policy='raw',run_id=f'{delay}_{run}',
                    classical_delay_ms=delay,mae=val))
    ranked,winner=macro_validation_selection(pd.DataFrame(rows))
    assert winner['model']=='B'
    assert winner['macro_mae']==2


def test_lock_immutable(tmp_path):
    lock=tmp_path/'lock.json'
    assert lock_selection(lock,{'a':'X'})
    assert not lock_selection(lock,{'a':'X'})
    with pytest.raises(FileExistsError):lock_selection(lock,{'a':'Y'})


def test_paired_deltas_and_seed_cluster():
    rows=[]
    for seed in range(10):
        for delay in (.1,.3,.5):
            run=f's{seed}_{delay}'
            for model,mae in [('selected_model',1.),('schedule_gated_average',2.)]:
                rows.append(dict(model=model,run_id=run,seed=seed,
                    classical_delay_ms=delay,mae=mae,rmse=mae,bias=0.))
    diff=paired_run_deltas(pd.DataFrame(rows))
    out=clustered_intervals(diff,reps=100,seed=31)
    assert len(diff)==30 and len(out)==4
    assert (out.mean_mae_improvement==1).all()
    assert (out.win_rate==1).all()


def test_duplicate_run_scores_rejected():
    rows=[]
    for model in ('selected_model','schedule_gated_average'):
        rows.append(dict(model=model,run_id='x',seed=1,classical_delay_ms=.1,mae=1,rmse=1,bias=0))
    frame=pd.DataFrame(rows)
    with pytest.raises(ValueError,match='Unpaired'):
        paired_run_deltas(pd.concat([frame,frame.iloc[:1]],ignore_index=True))
