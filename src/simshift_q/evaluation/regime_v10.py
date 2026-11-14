"""Calibration and run-isolated scoring for active-horizon regime forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import brier_score_loss, roc_auc_score


def fit_zero_classifier(X: np.ndarray, label: np.ndarray, eligible: np.ndarray, *, degree: int = 2):
    """Fit a transparent regularized classifier on eligible TRAIN windows only."""
    valid_X = np.asarray(X, dtype=float)[eligible]
    valid_y = np.asarray(label, dtype=int)[eligible]
    if len(valid_X) < 4 or set(np.unique(valid_y)) != {0, 1}:
        raise ValueError('Need both zero and nonzero active-horizon examples in training')
    if degree not in (1, 2):
        raise ValueError('Unsupported feature degree')
    model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                          StandardScaler(), LogisticRegression(C=.5,max_iter=4000))
    model.fit(valid_X, valid_y)
    return model


def active_zero_probabilities(classifier, features: np.ndarray,
                              eligible: np.ndarray) -> np.ndarray:
    prob = classifier.predict_proba(features)[:, 1].astype(float)
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise AssertionError('Invalid probability')
    return np.where(eligible, prob, 0.)


def fit_positive_rate(features: np.ndarray, targets: np.ndarray, future: np.ndarray,
                      *, neighbors: int = 16):
    """Fit a simple conditional count-rate regressor using positive TRAIN horizons."""
    active = (future[:, :, 0] > .5)
    good = (active.sum(axis=1) >= 2) & ((np.maximum(targets,0) * active).sum(axis=1) > 0)
    if good.sum() < 4:
        raise ValueError('Not enough positive training windows')
    rates = (np.maximum(targets[good],0) * active[good]).sum(axis=1) / active[good].sum(axis=1)
    model = make_pipeline(StandardScaler(), KNeighborsRegressor(
        n_neighbors=min(int(neighbors),int(good.sum())), weights='distance'))
    model.fit(features[good], rates)
    return model


def two_stage_forecast(conditional: np.ndarray, zero_probability: np.ndarray,
                       future: np.ndarray) -> np.ndarray:
    """E[Y|X] = (1-p_zero) E[Y|X, positive active-horizon delivery]."""
    count = np.asarray(conditional,float)
    p = np.asarray(zero_probability,float)
    if count.ndim != 2 or p.shape != (count.shape[0],) or future.shape[:2] != count.shape:
        raise ValueError('Mixture inputs disagree')
    if not np.isfinite(count).all() or not np.isfinite(p).all() or ((p < 0)|(p > 1)).any():
        raise ValueError('Invalid predictions/probabilities')
    return np.maximum(count,0) * (1-p[:,None]) * (future[:,:,0] > .5)


def score_zero_classifier(label: np.ndarray, eligible: np.ndarray, probability: np.ndarray,
                          index: pd.DataFrame, *, name: str, threshold: float = .5) -> pd.DataFrame:
    """Calculate Brier/sensitivity/false alarms per independent run."""
    if len(index) != len(label) or len(probability) != len(label):
        raise ValueError('Length mismatch')
    rows=[]
    for run_id, positions in index.groupby('run_id',sort=False).indices.items():
        ids=np.asarray(positions,int)
        ids=ids[eligible[ids]]
        if len(ids)==0:
            continue
        yt=np.asarray(label[ids],int); p=np.asarray(probability[ids],float)
        guess=p>=threshold
        positive=(yt==1); negative=~positive
        rows.append(dict(run_id=run_id,model=name,n_eligible=len(ids),
            brier=float(brier_score_loss(yt,p)),
            sensitivity=float(np.mean(guess[positive])) if positive.any() else np.nan,
            false_alarm_rate=float(np.mean(guess[negative])) if negative.any() else np.nan,
            mean_probability=float(p.mean()), zero_horizon_fraction=float(positive.mean()),
            positive_horizons=int(positive.sum())))
    return pd.DataFrame(rows)


def per_run_forecast_scores(truth: np.ndarray, forecasts: dict[str,np.ndarray],
                             index: pd.DataFrame, manifest: pd.DataFrame,
                             future: np.ndarray | None = None) -> pd.DataFrame:
    """Score active future steps; retain separate full-horizon MAE and run identity."""
    if len(index) != len(truth) or manifest.run_id.duplicated().any():
        raise ValueError('Bad run metadata')
    if future is not None and future.shape[:2] != truth.shape:
        raise ValueError('Invalid active schedule')
    mapped=index[['run_id']].merge(manifest[['run_id','seed','classical_delay_ms',
        'coherence_time_s','total_delivered_pairs']],on='run_id',how='left',sort=False,validate='many_to_one')
    if mapped.isna().any().any():
        raise ValueError('Incomplete conditions')
    rows=[]
    for name,pred in forecasts.items():
        if pred.shape != truth.shape or not np.isfinite(pred).all() or (pred < -1e-8).any():
            raise ValueError('Nonphysical forecast')
        for run_id, inds in index.groupby('run_id',sort=False).indices.items():
            ids=np.asarray(inds,int)
            error=np.abs(pred[ids]-truth[ids])
            m=mapped.iloc[ids[0]]
            active=(future[ids,:,0] > .5) if future is not None else np.ones_like(error,dtype=bool)
            mae_active=float(error[active].mean()) if active.any() else np.nan
            rows.append(dict(mae_active=mae_active,run_id=run_id,seed=int(m.seed),classical_delay_ms=float(m.classical_delay_ms),
                coherence_time_s=float(m.coherence_time_s),total_delivered_pairs=int(m.total_delivered_pairs),
                model=name,mae=float(error.mean()),rmse=float(np.sqrt(np.mean((pred[ids]-truth[ids])**2))),
                bias=float((pred[ids]-truth[ids]).mean())))
    return pd.DataFrame(rows)


def paired_model_delta(scores: pd.DataFrame, *, candidate: str, baseline: str,
                       n_boot: int = 1200, seed: int = 31) -> pd.DataFrame:
    """Bootstrap paired MAE differences by scenario seed across the complete condition grid."""
    keys=['run_id','seed','classical_delay_ms','coherence_time_s']
    a=scores.loc[scores.model==candidate,keys+['mae']].rename(columns={'mae':'candidate_mae'})
    b=scores.loc[scores.model==baseline,keys+['mae']].rename(columns={'mae':'baseline_mae'})
    paired=a.merge(b,on=keys,validate='one_to_one')
    if len(paired)!=len(a) or len(paired)!=len(b):
        raise AssertionError('Incomplete paired runs')
    paired['gain']=paired.baseline_mae-paired.candidate_mae
    seed_gains=paired.groupby('seed').gain.mean().to_numpy(float)
    rng=np.random.default_rng(seed)
    sampled=seed_gains[rng.integers(0,len(seed_gains),(n_boot,len(seed_gains)))].mean(axis=1)
    return pd.DataFrame([dict(candidate=candidate,baseline=baseline,n_scenarios=len(seed_gains),
        mean_mae_gain=float(seed_gains.mean()),low_95=float(np.quantile(sampled,.025)),
        high_95=float(np.quantile(sampled,.975)),scenario_win_rate=float(np.mean(seed_gains>0)))])
