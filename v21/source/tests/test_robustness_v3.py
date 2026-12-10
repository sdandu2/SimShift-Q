from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from simshift_q.data.robustness import build_robustness_plan, arm_manifest, with_delay_feature
from simshift_q.evaluation.robustness import per_run_bias, paired_skill, paired_delay_degradation


def settings():
    cfg = {'experiment_prefix':'test_v3','reference_delay_ms':0.1,
        'training_delays_ms':[0.1,0.2,0.4], 'test_delays_ms':[0.1,0.3,0.5],
        'splits':{'train':{'first_seed':10,'n_runs':6},'validation':{'first_seed':30,'n_runs':2},
                  'test':{'first_seed':40,'n_runs':2}},
        'scenario_design':{'design_seed':31,'request_start_ms':[70,90], 'request_end_ms':[190,230],
                           'min_request_duration_ms':70, 'request_memory_size':[3,6],
                           'quantum_link_length_km':[1.,2.]}}
    base={'simulation':{'coherence_time_s':10}}
    return base,cfg


def test_training_arms_have_equal_seeds_and_equal_run_counts():
    specs,views=build_robustness_plan(*settings())
    assert len(views['reference_only'])==len(views['mixed_delay'])==6
    assert set(views['reference_only'])==set(views['mixed_delay'])
    delay={s['run_id']:s['classical_delay_ms'] for s in specs}
    assert set(delay[k] for k in views['reference_only'].values())=={0.1}
    assert set(delay[k] for k in views['mixed_delay'].values())=={0.1,0.2,0.4}


def test_new_test_scenarios_paired_and_disjoint():
    specs,views=build_robustness_plan(*settings())
    test=[s for s in specs if s['split'] in ('test','shift_test')]
    assert len(test)==6
    for seed in (40,41):
        rows=[s for s in test if s['seed']==seed]
        assert {s['classical_delay_ms'] for s in rows}=={0.1,0.3,0.5}
        for field in ('request_start_ms','request_end_ms','request_memory_size','quantum_link_length_km'):
            assert len({s[field] for s in rows})==1


def test_arm_manifest_keeps_eval_runs_identical():
    specs, views=build_robustness_plan(*settings())
    manifest=pd.DataFrame([{k:v for k,v in s.items() if k!='config'} for s in specs])
    a=arm_manifest(manifest,views,'reference_only')
    b=arm_manifest(manifest,views,'mixed_delay')
    assert set(a.loc[a.split!='train','run_id'])==set(b.loc[b.split!='train','run_id'])
    assert set(a.loc[a.split=='train','seed'])==set(b.loc[b.split=='train','seed'])


def test_trace_delay_feature_is_known_constant():
    frame=pd.DataFrame({'new_delivered_pairs':[0,2,3]})
    out=with_delay_feature(frame,0.3)
    assert out['classical_delay_ms_known'].tolist()==[0.3]*3
    assert 'classical_delay_ms_known' not in frame.columns


def test_error_bias_tracks_signed_overprediction():
    index=pd.DataFrame({'run_id':['r1','r1'], 'seed':[5,5], 'classical_delay_ms':[.3,.3]})
    a=np.array([[1,2],[2,1]],dtype=float)
    p=a+3
    phase=np.full((2,2),'steady_active')
    scores=per_run_bias(a,p,index,phase)
    assert set(scores.phase)=={'all','steady_active'}
    assert np.allclose(scores.bias,3)
    assert np.allclose(scores.mae,3)


def test_paired_skill_same_run():
    df=pd.DataFrame([{'arm':'a','run_id':'r','phase':'all','model':'schedule_gated_average','mae':2.},
                     {'arm':'a','run_id':'r','phase':'all','model':'transformer','mae':1.}])
    scores=paired_skill(df)
    assert scores.loc[scores.model=='transformer','skill_vs_schedule_average'].iloc[0]==.5


def test_paired_degradation_matches_reference_seed():
    df=pd.DataFrame([
        {'arm':'a','model':'m','seed':5,'phase':'all','classical_delay_ms':.1,'mae':2.},
        {'arm':'a','model':'m','seed':5,'phase':'all','classical_delay_ms':.5,'mae':5.},
    ])
    result=paired_delay_degradation(df)
    assert result.loc[np.isclose(result.classical_delay_ms,.5),'mae_change_vs_reference'].iloc[0]==3


def test_unseen_test_delay_cannot_be_used_for_training():
    base,cfg=settings(); cfg['training_delays_ms']=[.1,.2,.3]
    with pytest.raises(ValueError, match='unseen'):
        build_robustness_plan(base,cfg)
