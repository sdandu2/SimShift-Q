"""V13-C risk diagnostics: no V13 test data is required by any test."""
import numpy as np
import pandas as pd
import pytest
from simshift_q.benchmarks.v13_reliability import (
    attenuation, eligible_zero_target, equal_family_weights,
    predict_zero_risk, train_family_oof_risk,
)


def test_zero_label_ignores_inactive_outcomes_and_ineligible_windows():
    truth=np.array([[0,0,0,100,100],[1,0,0,0,0],[0,0,2,0,0]],dtype=float)
    schedule=np.zeros((3,5,3),dtype=float)
    schedule[0,:3,0]=1
    schedule[1,:2,0]=1
    schedule[2,:1,0]=1
    eligible, labels=eligible_zero_target(truth,schedule)
    assert eligible.tolist()==[True,True,False]
    assert labels[:2].tolist()==[1,0]


def test_zero_target_rejects_nonfinite_negative_or_bad_schedule():
    y=np.zeros((2,5)); future=np.zeros((2,5,3))
    for altered,schedule in [(np.full((2,5),np.nan),future),
                             (np.full((2,5),-2),future),
                             (y,future[:,:4])]:
        with pytest.raises(ValueError):eligible_zero_target(altered,schedule)


def test_equal_family_weights_balanced():
    seeds=np.array([10,10,10,20,30,30]); w=equal_family_weights(seeds)
    assert w.sum()==pytest.approx(6)
    assert sum(w[seeds==10])==pytest.approx(sum(w[seeds==30]))
    assert sum(w[seeds==20])==pytest.approx(sum(w[seeds==30]))


def test_train_only_group_out_of_fold_calibration():
    rng=np.random.default_rng(31)
    seed=np.repeat(np.arange(10,14),35)
    x=rng.normal(size=(len(seed),6))
    y=(x[:,0]+x[:,1]*.25+np.sin(seed)>0).astype(int)
    fitted,calibrator,metadata=train_family_oof_risk(x,y,seed)
    p,pc=predict_zero_risk(fitted,calibrator,x[:5])
    assert p.shape==(5,) and pc.shape==(5,)
    assert ((p>=0)&(p<=1)).all() and ((pc>=0)&(pc<=1)).all()
    assert 'train_family_oof_brier_uncalibrated' in metadata


def test_family_oof_rejects_two_families():
    with pytest.raises(ValueError,match='>=3'):
        train_family_oof_risk(np.zeros((8,3)),np.arange(8)%2,np.repeat([1,2],4))


def test_attenuation_never_invents_delivery_in_inactive_bins():
    pred=np.ones((3,5))*2.0
    probs=np.array([.2,.75,1.])
    elig=np.array([True,False,True])
    active=np.array([[1,1,0,0,0],[1,0,0,0,0],[1,1,1,1,0]],dtype=bool)
    result=attenuation(pred,probs,elig,active,1.0)
    np.testing.assert_allclose(result[0,:2],1.6)
    assert result[0,2:].sum()==0
    assert result[1,0]==2.0
    assert result[2].sum()==0
    assert (result[~active]==0).all()


def test_attenuation_rejects_invalid_probability():
    with pytest.raises(ValueError):
        attenuation(np.ones((2,5)),np.array([.5,1.25]),np.ones(2,dtype=bool),np.ones((2,5),dtype=bool),1.)
