import numpy as np
import pandas as pd
import pytest
from simshift_q.data.regime_v10 import (causal_features, zero_active_horizon_labels,
    make_regime_test_specs)
from simshift_q.evaluation.regime_v10 import (fit_zero_classifier, active_zero_probabilities,
    two_stage_forecast, score_zero_classifier, paired_model_delta)


def test_zero_labels_exclude_inactive_future():
    y=np.array([[0.,0.,0.],[2.,0.,0.],[0.,0.,0.]],float)
    F=np.zeros((3,3,3),float);F[0,:2,0]=1;F[1,:3,0]=1;F[2,0,0]=1
    labels,eligible=zero_active_horizon_labels(y,F)
    assert labels.tolist()==[1,0,1]
    assert eligible.tolist()==[True,True,False]


def _small_features():
    X=np.zeros((2,4,2),np.float32)
    X[0,:,0]=[0,0,0,0]
    X[1,:,0]=[0,0,1,2]
    X[:,:,1]=1
    F=np.ones((2,3,3),np.float32)
    index=pd.DataFrame({'run_id':['a','b'],'forecast_origin_bin':[10,10]})
    manifest=pd.DataFrame({'run_id':['a','b'],'classical_delay_ms':[.3,.5],
        'coherence_time_s':[.001,.003], 'request_memory_size':[4,4],
        'quantum_link_length_km':[1.5,1.5], 'request_start_ms':[20,20],
        'request_end_ms':[200,200]})
    scaler=dict(input_columns=['new_delivered_pairs','scheduled_request_active'],
        feature_mean=[0,0],feature_std=[1,1])
    return X,F,index,manifest,scaler


def test_classifier_features_causal_and_consistent():
    X,F,index,manifest,scaler=_small_features()
    c,h=causal_features(X,F,index,manifest,scaler)
    assert c.shape==(2,7) and h.shape==(2,12)
    assert h[0,-1]==4 and h[1,-1]==0
    changed=F.copy(); changed[:,:,1:]+=100
    c2,h2=causal_features(X,changed,index,manifest,scaler)
    np.testing.assert_array_equal(c,c2)
    np.testing.assert_array_equal(h,h2)


def test_train_labels_and_mix_with_causal_future_gate():
    xx=np.arange(10).reshape(10,1).astype(float)
    labels=np.array([0,1]*5);ok=np.ones(10,bool)
    clf=fit_zero_classifier(xx,labels,ok,degree=1)
    p=active_zero_probabilities(clf,xx,ok)
    assert (p>=0).all() and (p<=1).all()
    future=np.ones((10,3,3),float)
    pred=np.ones((10,3),float)*5
    future[:,-1,0]=0
    mixed=two_stage_forecast(pred,p,future)
    assert (mixed[:,-1]==0).all() and (mixed[:,:2]>=0).all()
    out=score_zero_classifier(labels,ok,p,pd.DataFrame({'run_id':['a']*5+['b']*5}),name='x')
    assert len(out)==2


def test_paired_delta_by_scenario_not_window():
    rows=[]
    for seed in (1,2,3):
        for model,err in [('model',1.),('baseline',2.)]:
            rows.append({'run_id':f'{seed}', 'seed':seed,'classical_delay_ms':.1,
                'coherence_time_s':.001,'model':model,'mae':err})
    p=paired_model_delta(pd.DataFrame(rows),candidate='model',baseline='baseline',n_boot=30)
    assert p.mean_mae_gain.iloc[0]==1 and p.n_scenarios.iloc[0]==3
