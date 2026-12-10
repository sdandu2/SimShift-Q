from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from simshift_q.data.physical_v4 import build_physical_v4_plan
from simshift_q.models.physical_v4 import CountForecastHead, delay_weights, physical_postprocess
from simshift_q.evaluation.physical_v4 import paired_run_summary, bootstrap_run_mean


def cfg():
    c = dict(experiment_prefix='v4test',training_delays_ms=[.1,.2,.4],
        validation_delays_ms=[.1,.2,.4],test_delays_ms=[.1,.3,.5],
        splits={'train':{'first_seed':1,'n_runs':6},'validation':{'first_seed':20,'n_runs':2},
                'test':{'first_seed':30,'n_runs':2}},
        scenario_design={'design_seed':31,'request_start_ms':[70,90],
            'request_end_ms':[190,230], 'min_request_duration_ms':70,
            'request_memory_size':[3,6],'quantum_link_length_km':[1.,2.]})
    b={'simulation':{'coherence_time_s':10}}
    return b,c


def test_plan_balanced_and_split_safe():
    s=build_physical_v4_plan(*cfg())
    assert len(s)==6+6+6
    assert {x['classical_delay_ms'] for x in s if x['split']=='train'}=={.1,.2,.4}
    assert set(x['seed'] for x in s if x['split']=='train').isdisjoint(x['seed'] for x in s if x['split']!='train')


def test_test_and_validation_pairs_preserve_scenario():
    s=build_physical_v4_plan(*cfg())
    for seed in (20,21,30,31):
        matched=[x for x in s if x['seed']==seed]
        assert len(matched)==3
        assert len({x['request_memory_size'] for x in matched})==1
        assert len({x['quantum_link_length_km'] for x in matched})==1


def test_no_test_delay_in_training():
    b,c=cfg();c['training_delays_ms']=[.1,.3,.4];c['validation_delays_ms']=[.1,.3,.4]
    with pytest.raises(ValueError,match='unseen'):
        build_physical_v4_plan(b,c)


def test_reference_weights():
    idx=pd.DataFrame({'classical_delay_ms':[.1,.2,.4,.1]})
    assert delay_weights(idx,reference_weight=2,other_weight=1).tolist()==[2,1,1,2]


class _Dummy(nn.Module):
    def forward(self, history, future_known=None):
        return history[:, :2, :1].squeeze(-1)


def test_count_head_nonnegative_in_raw_units():
    x=torch.tensor([[[-10.],[-5.]]]); y=CountForecastHead(_Dummy(),1.,2.,True)(x)
    raw=y*2+1
    assert torch.all(raw>=0)
    assert float(raw.max())<.01


def test_linear_head_does_not_silently_clip():
    x=torch.tensor([[[-10.],[-5.]]]); y=CountForecastHead(_Dummy(),1.,2.,False)(x)
    assert torch.all(y<0)


def test_gate_and_clip_never_negative():
    p=np.array([[-2,5,-1]],float)
    active=np.array([[0,1,0]],float)
    assert physical_postprocess(p,active_mask=active,clip=True,schedule_gate=True).tolist()==[[0.,5.,0.]]


def test_run_level_unit_is_one_run_not_window():
    truth=np.ones((4,2),float)
    pred=truth+1
    idx=pd.DataFrame({'run_id':['a','a','b','b'],'seed':[1,1,2,2],
        'split':['test']*4,'classical_delay_ms':[.1,.1,.3,.3]})
    score=paired_run_summary(truth,pred,idx,model='m',mode='raw')
    assert len(score)==2
    assert score.mae.tolist()==[1.,1.]


def test_run_bootstrap_reproducible():
    assert bootstrap_run_mean([1.,3.,5.],seed=31,reps=100)==bootstrap_run_mean([1.,3.,5.],seed=31,reps=100)
