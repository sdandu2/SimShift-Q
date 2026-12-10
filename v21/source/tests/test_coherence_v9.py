from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from simshift_q.data.coherence_v9 import make_v9_specs, add_coherence_feature, audit_v9_specs
from simshift_q.data.coherence_windows_v9 import prepare_v9_windows
from simshift_q.evaluation.coherence_v9 import condition_rate_forecast, paired_advantage


def design():
    return {'experiment_prefix':'v9test','scenario_design':dict(design_seed=31,request_start_ms=[70],
        request_end_ms=[190],min_request_duration_ms=70,request_memory_size=[3],quantum_link_length_km=[1.0]),
        'splits':{
            'train':dict(first_seed=14000,n_scenarios=2,signaling_delays_ms=[.1,.4],coherence_times_s=[.001,.01,10]),
            'validation':dict(first_seed=15000,n_scenarios=2,signaling_delays_ms=[.1,.4],coherence_times_s=[.001,.01,10]),
            'test':dict(first_seed=16000,n_scenarios=2,signaling_delays_ms=[.1,.3],coherence_times_s=[.001,.002,10])}}


def base():
    return {'random_seed':31,'simulation':{'request_start_ms':20,'request_end_ms':230,
        'request_memory_size':6,'quantum_link_length_km':1.,'classical_delay_ms':.1,'coherence_time_s':10.}}


def test_specs_are_paired_and_isolated():
    specs=make_v9_specs(base(),design())
    assert len(specs)==(2*6)+(2*6)+(2*6)
    assert not set(s['seed'] for s in specs if s['split']=='train') & set(s['seed'] for s in specs if s['split']=='test')


def test_cross_split_reuse_rejected():
    specs=make_v9_specs(base(),design())
    specs[-1]['seed']=14000
    with pytest.raises(AssertionError):audit_v9_specs(specs,design())


def test_coherence_feature_causal_known():
    df=add_coherence_feature(pd.DataFrame({'new_delivered_pairs':[0.,3.]}),.001)
    assert np.allclose(df.log10_coherence_ms_known,0)
    with pytest.raises(ValueError): add_coherence_feature(df,0)


def test_condition_rate_only_uses_given_calibration():
    calibration=pd.DataFrame({'delay':[.1,.4], 'log_coherence':[0.,1.], 'rate':[0.,5.]})
    index=pd.DataFrame({'run_id':['x','x']})
    manifest=pd.DataFrame({'run_id':['x'], 'classical_delay_ms':[.1], 'coherence_time_s':[.001]})
    mask=np.ones((2,5,3),np.float32); mask[:,3:,0]=0
    out=condition_rate_forecast(index,manifest,calibration,mask,n_neighbors=1)
    assert out.shape==(2,5)
    assert np.all(out==0.)


def test_pair_improvement_sign():
    rows=[]
    for j in range(3):
        for m,err in [('aware',1.0),('baseline',2.0)]:
            rows.append(dict(run_id=str(j),seed=j,classical_delay_ms=.1,coherence_time_s=.001,model=m,mae=err))
    score=paired_advantage(pd.DataFrame(rows),model='aware',baseline='baseline',bootstrap=20)
    assert score.mean_mae_improvement.iloc[0]==1.0
