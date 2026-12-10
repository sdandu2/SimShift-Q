"""Memory-coherence experiment planning, simulator parameter consistency, and paired inference."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest

from simshift_q.data.memory_v6 import (memory_plan, audit_memory_plan, memory_token,
    pilot_sensitivity)
from simshift_q.evaluation.memory_v6 import (paired_memory_skill, memory_bootstrap,
    paired_memory_degradation)
from simshift_q.simulation.sequence_runner import configure_memory_lifetime


def design():
    return dict(experiment_prefix='unit_memory_v6',pilot_first_seed=9800,pilot_scenarios=2,
        test_first_seed=10000,test_scenarios=4,design_seed=31,
        pilot_coherence_s=[10,.1,.01,.001],evaluation_coherence_s=[10,.01,.001],
        pilot_delays_ms=[.3],evaluation_delays_ms=[.1,.3,.5],
        request_start_ms=[70,90],request_end_ms=[190,230],
        min_request_duration_ms=70,request_memory_size=[3,6],
        quantum_link_length_km=[1.,2.])


def test_paired_memory_design_and_disjoint_seeds():
    pilot, test = memory_plan({'simulation':{'coherence_time_s':10}}, design(),
                              banned_seeds=[6000,6500,7000,9000])
    assert len(pilot)==8 and len(test)==36
    assert len({s['run_id'] for s in [*pilot,*test]})==44
    for seed in (10000,10001,10002,10003):
        frame=[x for x in test if x['seed']==seed]
        assert len(frame)==9
        assert {x['coherence_time_s'] for x in frame}=={10,.01,.001}
        assert {x['classical_delay_ms'] for x in frame}=={.1,.3,.5}
        assert len({x['request_end_ms'] for x in frame})==1


def test_invalid_memory_plan_refused():
    with pytest.raises(ValueError,match='overlap'):
        memory_plan({'simulation':{}},design(),banned_seeds=[10001])
    with pytest.raises(ValueError,match='positive'):
        memory_token(-0.01)
    bad=design();bad['evaluation_coherence_s']=[.01,.001]
    with pytest.raises(ValueError,match='including 10'):
        memory_plan({'simulation':{}},bad)


def test_pairing_audit_catches_nonmatched_request():
    pilot, test = memory_plan({'simulation':{}},design())
    wrong=deepcopy([*pilot,*test]);wrong[-1]['request_memory_size']=99
    with pytest.raises(AssertionError,match='Paired'):
        audit_memory_plan(wrong,design())


class DummyMemory:
    def __init__(self):
        self.coherence_time=1.
        self.decoherence_rate=1.
        self.n=0
    def expire(self):
        self.n+=1

class DummyArray:
    def __init__(self):
        self.memories=[DummyMemory(),DummyMemory()]
    def update_memory_params(self,k,v):
        for m in self.memories:setattr(m,k,v)


def test_coherence_rate_and_expiration_instrumentation():
    array=DummyArray();events={}
    configure_memory_lifetime(array,.01,expiration_counter=events,router_name='r1')
    assert all(m.decoherence_rate==100 for m in array.memories)
    array.memories[0].expire()
    array.memories[1].expire()
    assert events=={'r1':2} and sum(m.n for m in array.memories)==2
    with pytest.raises(ValueError):configure_memory_lifetime(array,0)


def test_pilot_sensitivity_reference_pairing():
    frame=pd.DataFrame([dict(seed=seed,classical_delay_ms=.3,coherence_time_s=c,
        total_delivered_pairs=100 if c==10 else 20) for seed in (1,2) for c in (10.,.01)])
    output=pilot_sensitivity(frame)
    assert set(output.reference_pairs)=={100}
    assert set(output.loc[output.coherence_time_s==.01,'relative_change'])=={-.8}


def scores():
    rows=[]
    for seed in range(8):
        for delay in (.1,.3,.5):
            for c in (10.,.01,.001):
                run=f'{seed}-{delay}-{c}'
                rows.extend([dict(run_id=run,seed=seed,classical_delay_ms=delay,
                    coherence_time_s=c,model=name,mae=mae,bias=0.)
                    for name,mae in [('selected_model',.8),('schedule_gated_average',1.2)]])
    return pd.DataFrame(rows)


def test_paired_memory_bootstrap_cluster():
    pairs=paired_memory_skill(scores())
    out=memory_bootstrap(pairs,repetitions=200,seed=31)
    assert len(out)==9
    assert np.allclose(out.mean_mae_improvement,.4)
    assert np.all(out.win_rate==1)
    delta=paired_memory_degradation(pairs)
    assert np.allclose(delta.model_mae_change,0)


def test_missing_arms_refused():
    frame=scores()
    with pytest.raises(AssertionError,match='pairing'):
        paired_memory_skill(frame.iloc[1:])
