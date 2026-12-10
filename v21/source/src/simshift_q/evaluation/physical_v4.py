"""Per-run metrics and one-cluster-per-scenario uncertainty summaries."""

from __future__ import annotations
import numpy as np
import pandas as pd


def paired_run_summary(truth, predicted, index: pd.DataFrame, *, model: str, mode: str) -> pd.DataFrame:
    if truth.shape != predicted.shape or len(truth)!=len(index):
        raise ValueError('Forecast/index alignment mismatch')
    rows=[]
    for run_id, positions in index.groupby('run_id',sort=False).indices.items():
        ids=np.asarray(positions,int); a=np.asarray(truth[ids],float); p=np.asarray(predicted[ids],float)
        info=index.iloc[ids[0]]
        rows.append(dict(run_id=run_id,seed=int(info['seed']),split=info['split'],
            classical_delay_ms=float(info['classical_delay_ms']),model=model,mode=mode,
            mae=float(np.abs(p-a).mean()),rmse=float(np.sqrt(((p-a)**2).mean())),
            bias=float((p-a).mean()),negative_pct=100.*float(np.mean(p<0)),
            mean_observed=float(a.mean()),mean_predicted=float(p.mean()),
            relative_mae=float(np.abs(p-a).mean()/max(a.mean(),1e-6))))
    return pd.DataFrame(rows)


def matched_skill(scores: pd.DataFrame, baseline: str='schedule_gated_average', mode: str='default'):
    keys=['run_id','seed','classical_delay_ms']
    subset=scores[scores['mode']==mode]
    base=subset.loc[subset.model==baseline,[*keys,'mae']].rename(columns={'mae':'baseline_mae'})
    if base.duplicated(keys).any(): raise ValueError('Repeated baseline run')
    merged=subset.merge(base,on=keys,how='left',validate='many_to_one')
    if merged.baseline_mae.isna().any():raise ValueError('Unmatched baseline')
    merged['skill']=np.where(merged.baseline_mae>0,1.-merged.mae/merged.baseline_mae,np.nan)
    return merged


def bootstrap_run_mean(values, *, reps=1000, seed=31):
    values=np.asarray(values,float)
    if len(values)<2 or not np.isfinite(values).all() or reps<1:
        raise ValueError('Need >=2 finite independent runs')
    rng=np.random.default_rng(seed)
    samples=values[rng.integers(len(values),size=(reps,len(values)))].mean(axis=1)
    return float(values.mean()),float(np.quantile(samples,.025)),float(np.quantile(samples,.975))
