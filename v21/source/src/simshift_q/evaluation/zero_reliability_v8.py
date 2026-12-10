"""Frozen zero-warning policy selection, detection latency, and independent-run analysis."""
from __future__ import annotations
import numpy as np
import pandas as pd
from simshift_q.evaluation.memory_v7 import causal_zero_alert, zero_gate_predictions


def policy_forecasts(X: np.ndarray, F: np.ndarray, scaler: dict,
                     frozen: np.ndarray, policy: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute a frozen, causal postprocessor; 'none' makes no changes."""
    if policy == 'none':
        return frozen.copy(), np.zeros(len(frozen), dtype=bool)
    if not policy.startswith('last_') or not policy.endswith('_active_zeros'):
        raise ValueError(f'Unknown zero-history policy: {policy}')
    try:
        k = int(policy[len('last_'):-len('_active_zeros')])
    except ValueError as error:
        raise ValueError('Malformed history policy') from error
    if k < 1:
        raise ValueError('At least one active zero is required')
    alerts = causal_zero_alert(X, scaler, consecutive_active_bins=k)
    return zero_gate_predictions(frozen, alerts, F[:, :, 0]), alerts


def select_zero_policy(validation_scores: pd.DataFrame, *, baseline_model='frozen_model') -> tuple[pd.DataFrame, dict]:
    """Select globally by equal condition-weighted RUN-level MAE; ties prefer no gate."""
    keys=['policy','run_id','classical_delay_ms','coherence_time_s','mae']
    if validation_scores.empty or not set(keys).issubset(validation_scores.columns):
        raise ValueError('Missing validation policy scores')
    if validation_scores.duplicated(['policy','run_id']).any() or not np.isfinite(validation_scores.mae).all():
        raise ValueError('Duplicate or nonfinite policy scores')
    policies=validation_scores.policy.unique().tolist()
    ref=validation_scores[validation_scores.policy==policies[0]]
    reference=set(ref.run_id)
    rows=[]
    for policy, group in validation_scores.groupby('policy'):
        if set(group.run_id) != reference:
            raise ValueError('Validation policies must use the same runs')
        conditions=group.groupby(['classical_delay_ms','coherence_time_s']).agg(
            mean_run_mae=('mae','mean'), n_runs=('run_id','nunique')).reset_index()
        if conditions.n_runs.nunique()!=1:
            raise ValueError('Unequal numbers of scenarios per validation condition')
        rows.append({'policy':policy,'macro_mae':float(conditions.mean_run_mae.mean()),
                    'worst_condition_mae':float(conditions.mean_run_mae.max()),
                    'runs_per_condition':int(conditions.n_runs.iloc[0])})
    ranking=pd.DataFrame(rows)
    ranking['prefer_no_gate']=(ranking.policy!='none').astype(int)
    ranking=ranking.sort_values(['macro_mae','worst_condition_mae','prefer_no_gate','policy']).reset_index(drop=True)
    return ranking, ranking.iloc[0][['policy','macro_mae','worst_condition_mae']].to_dict()


def score_alerts_by_run(index: pd.DataFrame, manifest: pd.DataFrame, alerts: np.ndarray,
                        future_active: np.ndarray, *, bin_ms: float) -> pd.DataFrame:
    """Report first detection latency measured from scheduled request start (retrospective scoring)."""
    if len(index)!=len(alerts) or future_active.shape[0]!=len(index) or bin_ms<=0:
        raise ValueError('Mismatched detection arrays')
    if manifest.run_id.duplicated().any():
        raise ValueError('Duplicate runs')
    metadata=manifest.set_index('run_id')
    rows=[]
    for run_id, ids in index.groupby('run_id',sort=False).indices.items():
        ids=np.asarray(ids,dtype=int)
        order=np.argsort(index.iloc[ids].forecast_origin_bin.to_numpy())
        ids=ids[order]
        eligible=np.any(future_active[ids]>.5,axis=1)
        flagged=eligible & alerts[ids]
        row=metadata.loc[run_id]
        first_origin=(int(index.iloc[ids[flagged][0]].forecast_origin_bin) if flagged.any() else np.nan)
        first_active_bin=int(np.floor(float(row.request_start_ms)/bin_ms))+1
        detection_ms=float((first_origin-first_active_bin)*bin_ms) if flagged.any() else np.nan
        if np.isfinite(detection_ms) and detection_ms < -1e-6:
            raise AssertionError('Alert preceded scheduled request activity')
        rows.append(dict(run_id=run_id, seed=int(row.seed),
            classical_delay_ms=float(row.classical_delay_ms),coherence_time_s=float(row.coherence_time_s),
            is_zero_throughput=bool(row.total_delivered_pairs==0),
            ever_alerted=bool(flagged.any()),first_alert_origin_bin=first_origin,
            delay_from_start_ms=detection_ms, eligible_origins=int(eligible.sum()),
            alert_origins=int(flagged.sum())))
    return pd.DataFrame(rows)


def detection_rates(detection:pd.DataFrame) -> pd.DataFrame:
    """Report sensitivity and false-alarm rates only where denominators exist."""
    rows=[]
    for (delay,coherence),g in detection.groupby(['classical_delay_ms','coherence_time_s']):
        zeros=g.is_zero_throughput.astype(bool)
        alarm=g.ever_alerted.astype(bool)
        rows.append(dict(classical_delay_ms=delay,coherence_time_s=coherence,
            n_runs=len(g),n_zero=int(zeros.sum()),n_nonzero=int((~zeros).sum()),
            sensitivity=float(alarm[zeros].mean()) if zeros.any() else np.nan,
            false_alarm_rate=float(alarm[~zeros].mean()) if (~zeros).any() else np.nan,
            mean_detection_ms=float(g.loc[zeros & alarm,'delay_from_start_ms'].mean())
                if (zeros & alarm).any() else np.nan))
    return pd.DataFrame(rows)


def paired_policy_bootstrap(scores: pd.DataFrame, *, proposed='selected_zero_policy',
                            baseline='schedule_gated_average', repetitions=2000,seed=31) -> pd.DataFrame:
    """Resample independent scenario seeds, preserving their complete paired condition grid."""
    keys=['run_id','seed','classical_delay_ms','coherence_time_s']
    a=scores.loc[scores.model==proposed,keys+['mae']].rename(columns={'mae':'model_mae'})
    b=scores.loc[scores.model==baseline,keys+['mae']].rename(columns={'mae':'baseline_mae'})
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError('Duplicate paired run scores')
    pairs=a.merge(b,on=keys,validate='one_to_one')
    if len(pairs)!=len(a) or len(pairs)!=len(b):
        raise ValueError('Missing paired observations')
    pairs['improvement']=pairs.baseline_mae-pairs.model_mae
    wide=pairs.pivot(index='seed',columns=['classical_delay_ms','coherence_time_s'],values='improvement')
    if len(wide)<2 or wide.isna().any().any() or repetitions<100:
        raise ValueError('Need at least two fully paired runs per cell and >=100 bootstrap draws')
    arr=wide.to_numpy()
    rng=np.random.default_rng(seed)
    sampled=arr[rng.integers(0,len(arr),size=(repetitions,len(arr)))].mean(axis=1)
    rows=[]
    for j,(delay,coherence) in enumerate(wide.columns):
        rows.append(dict(classical_delay_ms=float(delay),coherence_time_s=float(coherence),
            n_runs=len(arr),mean_mae_improvement=float(arr[:,j].mean()),
            low_95=float(np.quantile(sampled[:,j],.025)),
            high_95=float(np.quantile(sampled[:,j],.975)),
            win_rate=float((arr[:,j]>0).mean())))
    return pd.DataFrame(rows)
