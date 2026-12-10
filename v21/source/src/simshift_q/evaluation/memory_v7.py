"""Causal zero-throughput warning, run-level detection, and paired diagnostics."""
from __future__ import annotations
import numpy as np
import pandas as pd


def causal_zero_alert(X: np.ndarray, scaler: dict, *, active_column='scheduled_request_active',
                      target_column='new_delivered_pairs', consecutive_active_bins=4) -> np.ndarray:
    """Alarm only after k consecutive *observed* active bins with zero deliveries.

    X is already normalized by the saved V4 TRAIN scaler; no future labels are read.
    """
    names = scaler['input_columns']
    if active_column not in names or target_column not in names:
        raise ValueError('Required historical columns absent from frozen scaler')
    if X.ndim != 3 or X.shape[-1] != len(names) or not 1 <= consecutive_active_bins <= X.shape[1]:
        raise ValueError('Invalid history tensor or consecutive_active_bins')
    active_id = names.index(active_column)
    delivery_id = names.index(target_column)
    mu = np.asarray(scaler['feature_mean'],dtype=float)
    sd = np.asarray(scaler['feature_std'],dtype=float)
    active = X[:, -consecutive_active_bins:, active_id] * sd[active_id] + mu[active_id]
    delivered = X[:, -consecutive_active_bins:, delivery_id] * sd[delivery_id] + mu[delivery_id]
    if not np.isfinite(active).all() or not np.isfinite(delivered).all():
        raise ValueError('History must be finite')
    return (np.all(active > .5, axis=1) & np.all(np.abs(delivered) < 1e-4, axis=1))


def zero_gate_predictions(forecasts: np.ndarray, alerts: np.ndarray, future_active: np.ndarray) -> np.ndarray:
    """Only change active future forecasts when historical evidence raises an alarm."""
    if forecasts.ndim != 2 or future_active.shape != forecasts.shape or alerts.shape != (len(forecasts),):
        raise ValueError('Prediction/alert/future-mask shapes differ')
    out = np.asarray(forecasts,dtype=float).copy()
    out[alerts, :] = np.where(future_active[alerts] > .5, 0.0, out[alerts, :])
    return out


def zero_detection_by_run(index: pd.DataFrame, manifest: pd.DataFrame,
                          alerts: np.ndarray, future_active: np.ndarray) -> pd.DataFrame:
    """Score causal alerts against a RETROSPECTIVE entire-run zero-throughput label.

    The outcome label is used for analysis only and never affects the alarm.
    """
    if len(index) != len(alerts) or future_active.shape[0] != len(index):
        raise ValueError('Unaligned detector inputs')
    if manifest.run_id.duplicated().any():
        raise ValueError('Duplicate run identifiers')
    rows=[]
    for run_id, ids in index.groupby('run_id', sort=False).indices.items():
        ids=np.asarray(ids,dtype=int)
        future_opportunities = (future_active[ids] > .5).any(axis=1)
        eligible = alerts[ids] & future_opportunities
        meta=manifest.loc[manifest.run_id == run_id]
        if len(meta)!=1:raise ValueError(f'Missing manifest row: {run_id}')
        m=meta.iloc[0]
        rows.append(dict(run_id=run_id,seed=int(m.seed),
            classical_delay_ms=float(m.classical_delay_ms), coherence_time_s=float(m.coherence_time_s),
            is_zero_throughput=bool(m.total_delivered_pairs == 0),
            ever_alerted=bool(eligible.any()),
            eligible_forecast_origins=int(future_opportunities.sum()),
            alert_origins=int(eligible.sum()),
            first_alert_origin_bin=(int(index.iloc[ids[eligible][0]].forecast_origin_bin)
                                    if eligible.any() else np.nan)))
    return pd.DataFrame(rows)


def sweep_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    """Summarize paired outcomes and estimate zero-run incidence, not a sharp threshold."""
    return manifest.groupby(['classical_delay_ms','coherence_time_s'],as_index=False).agg(
        runs=('run_id','nunique'), mean_pairs=('total_delivered_pairs','mean'),
        std_pairs=('total_delivered_pairs','std'),
        zero_run_fraction=('total_delivered_pairs',lambda s:float((s==0).mean())),
        mean_expirations=('expiration_events','mean'))


def matched_bootstrap(scores: pd.DataFrame, *, model='selected_model',
                      baseline='schedule_gated_average', repetitions=2000, seed=31) -> pd.DataFrame:
    """Bootstrap paired MAE improvements using complete scenario seeds as clusters."""
    keys=['run_id','seed','classical_delay_ms','coherence_time_s']
    a=scores[scores.model==model][keys+['mae']].rename(columns={'mae':'model_mae'})
    b=scores[scores.model==baseline][keys+['mae']].rename(columns={'mae':'baseline_mae'})
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError('Duplicated model scores')
    joined=a.merge(b,on=keys,validate='one_to_one')
    if len(joined)!=len(a) or len(joined)!=len(b):
        raise ValueError('Incomplete paired scores')
    joined['improvement']=joined.baseline_mae-joined.model_mae
    wide=joined.pivot(index='seed',columns=['classical_delay_ms','coherence_time_s'],values='improvement')
    if len(wide)<2 or wide.isna().any().any() or repetitions<100:
        raise ValueError('Need at least two fully paired scenarios and 100 bootstrap draws')
    arr=wide.to_numpy()
    rng=np.random.default_rng(seed)
    sampled=arr[rng.integers(0,len(arr),size=(repetitions,len(arr)))].mean(axis=1)
    rows=[]
    for col,(delay,coherence) in enumerate(wide.columns):
        rows.append(dict(classical_delay_ms=float(delay),coherence_time_s=float(coherence),
            n_scenarios=len(arr),mean_mae_improvement=float(arr[:,col].mean()),
            low_95=float(np.quantile(sampled[:,col],.025)),
            high_95=float(np.quantile(sampled[:,col],.975)),
            win_rate=float((arr[:,col]>0).mean())))
    return pd.DataFrame(rows)
