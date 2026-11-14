"""Training-only coherence-aware rate comparator and run-level evaluations."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def fit_condition_rates(manifest: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Fit scenario rate using only the training traces' active time bins."""
    if set(manifest['split']) != {'train'}:
        raise ValueError('Calibration expects training runs only')
    rows=[]
    for r in manifest.itertuples(index=False):
        trace=pd.read_csv(Path(root)/r.raw_csv)
        active=trace.loc[trace.scheduled_request_active>0.5,'new_delivered_pairs']
        if active.empty:
            raise ValueError('No active bins in training run')
        rows.append(dict(delay=float(r.classical_delay_ms),
            log_coherence=np.log10(1000.*float(r.coherence_time_s)),
            rate=float(active.mean())))
    result=pd.DataFrame(rows)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Nonfinite training rate calibration')
    return result


def condition_rate_forecast(index: pd.DataFrame, manifest: pd.DataFrame,
                            calibration: pd.DataFrame, schedule: np.ndarray,
                            *, n_neighbors: int = 4) -> np.ndarray:
    """Nearest-neighbor active rate using known delay/coherence, fitted on training only."""
    if n_neighbors<1 or calibration.empty:
        raise ValueError('Invalid calibration')
    info=index[['run_id']].merge(manifest[['run_id','classical_delay_ms','coherence_time_s']],
                                on='run_id',how='left',sort=False,validate='many_to_one')
    if info.isna().any().any():
        raise ValueError('Missing run condition')
    a=calibration[['delay','log_coherence']].to_numpy(float)
    b=np.column_stack([info.classical_delay_ms.to_numpy(float),
                       np.log10(1000.*info.coherence_time_s.to_numpy(float))])
    span=np.maximum(a.max(axis=0)-a.min(axis=0),0.1)
    distances=np.linalg.norm((b[:,None,:]-a[None,:,:])/span[None,None,:],axis=-1)
    nearest=np.argsort(distances,axis=1,kind='stable')[:,:min(n_neighbors,len(a))]
    ds=np.take_along_axis(distances,nearest,axis=1)
    rates=calibration.rate.to_numpy(float)[nearest]
    weights=1./np.maximum(ds,1e-6)
    estimated=(weights*rates).sum(axis=1)/weights.sum(axis=1)
    if schedule.shape[:2] != (len(index), schedule.shape[1]) or schedule.shape[-1]<1:
        raise ValueError('Invalid future schedule shape')
    return (estimated[:,None]*schedule[:,:,0]).astype(np.float32)


def run_scores_with_conditions(truth, predictions: dict[str,np.ndarray], index: pd.DataFrame,
                               manifest: pd.DataFrame) -> pd.DataFrame:
    from simshift_q.evaluation.physical_v4 import paired_run_summary
    info=manifest[['run_id','coherence_time_s','total_delivered_pairs']]
    out=[]
    for name,pred in predictions.items():
        if truth.shape != pred.shape or not np.isfinite(pred).all():
            raise ValueError('Invalid forecast')
        if np.any(pred < -1e-6):
            raise AssertionError('Negative count forecast')
        s=paired_run_summary(truth,pred,index,model=name,mode='default')
        out.append(s.merge(info,on='run_id',how='left',validate='many_to_one'))
    scores=pd.concat(out,ignore_index=True)
    if scores[['coherence_time_s','total_delivered_pairs']].isna().any().any():
        raise AssertionError('Missing conditions in run scores')
    return scores


def paired_advantage(scores: pd.DataFrame, *, model: str,
                     baseline: str, bootstrap: int = 1500, seed: int = 31) -> pd.DataFrame:
    """Paired confidence intervals resampling independent scenario seeds."""
    keys=['run_id','seed','classical_delay_ms','coherence_time_s']
    a=scores.loc[scores.model==model,keys+['mae']].rename(columns={'mae':'model_mae'})
    b=scores.loc[scores.model==baseline,keys+['mae']].rename(columns={'mae':'baseline_mae'})
    paired=a.merge(b,on=keys,validate='one_to_one')
    if len(paired)!=len(a) or len(paired)!=len(b):
        raise AssertionError('Missing comparison run')
    paired['gain']=paired.baseline_mae-paired.model_mae
    result=[]
    rng=np.random.default_rng(seed)
    for (d,c),g in paired.groupby(['classical_delay_ms','coherence_time_s']):
        x=g.gain.to_numpy(float)
        if len(x)<2:
            continue
        means=x[rng.integers(0,len(x),(bootstrap,len(x)))].mean(axis=1)
        result.append(dict(classical_delay_ms=d,coherence_time_s=c,n_runs=len(x),
            mean_mae_improvement=x.mean(),low_95=np.quantile(means,.025),
            high_95=np.quantile(means,.975),win_rate=np.mean(x>0)))
    return pd.DataFrame(result)
