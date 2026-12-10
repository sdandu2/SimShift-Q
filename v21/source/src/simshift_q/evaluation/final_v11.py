"""Paired, scenario-clustered inference and regime-level final forecast diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd


KEYS = ['run_id','seed','classical_delay_ms','coherence_time_s']


def paired_improvements(scores: pd.DataFrame, *, candidate: str, baseline: str) -> pd.DataFrame:
    """Join run-level scores 1:1; positive gain means candidate has smaller error."""
    a = scores[scores.model == candidate][KEYS+['mae','mae_active']].rename(columns={'mae':'candidate_mae','mae_active':'candidate_active_mae'})
    b = scores[scores.model == baseline][KEYS+['mae','mae_active']].rename(columns={'mae':'baseline_mae','mae_active':'baseline_active_mae'})
    if a.empty or b.empty or a.duplicated(KEYS).any() or b.duplicated(KEYS).any():
        raise ValueError('Incomplete or repeated model scores')
    out = a.merge(b,on=KEYS,validate='one_to_one')
    if len(out) != len(a) or len(out) != len(b):
        raise AssertionError('Missing paired run')
    out['gain'] = out.baseline_mae - out.candidate_mae
    out['active_gain'] = out.baseline_active_mae - out.candidate_active_mae
    return out


def clustered_gain_intervals(pairs: pd.DataFrame, *, reps: int = 2000, seed: int = 31) -> pd.DataFrame:
    """Resample entire scenario seeds, preserving each complete paired condition grid."""
    if reps < 100 or pairs.empty or pairs.duplicated(KEYS).any():
        raise ValueError('Bad bootstrap input')
    seeds = np.sort(pairs.seed.unique())
    if len(seeds) < 2:
        raise ValueError('At least two independent scenario seeds required')
    all_conditions = set(map(tuple,pairs[['classical_delay_ms','coherence_time_s']].to_numpy(float)))
    for _, block in pairs.groupby('seed'):
        if len(block) != len(all_conditions) or set(map(tuple,block[['classical_delay_ms','coherence_time_s']].to_numpy(float))) != all_conditions:
            raise AssertionError('Bootstrap requires complete paired scenario conditions')
    rng = np.random.default_rng(seed)
    resampled = rng.integers(len(seeds),size=(reps,len(seeds)))
    rows=[]
    def record(group: pd.DataFrame, label: str, delay=None, coherence=None):
        by_seed = group.groupby('seed').gain.mean().reindex(seeds).to_numpy(float)
        if not np.isfinite(by_seed).all():
            raise AssertionError('Incomplete confidence interval cohort')
        draws = by_seed[resampled].mean(axis=1)
        rows.append(dict(group=label,classical_delay_ms=delay,coherence_time_s=coherence,
            n_scenarios=len(seeds),mean_mae_improvement=float(by_seed.mean()),
            low_95=float(np.quantile(draws,.025)),high_95=float(np.quantile(draws,.975)),
            scenario_win_rate=float(np.mean(by_seed>0))))
    record(pairs,'overall')
    for delay,group in pairs.groupby('classical_delay_ms'):
        record(group,'delay',delay=float(delay))
    for c,group in pairs.groupby('coherence_time_s'):
        record(group,'coherence',coherence=float(c))
    for (d,c),group in pairs.groupby(['classical_delay_ms','coherence_time_s']):
        record(group,'condition',delay=float(d),coherence=float(c))
    return pd.DataFrame(rows)


def score_phases(truth: np.ndarray, predictions: dict[str,np.ndarray],
                 index: pd.DataFrame, manifest: pd.DataFrame,
                 *, horizon: int, time_bin_ms: float) -> pd.DataFrame:
    """Macro phase errors: each run contributes at most one value per observed phase."""
    from simshift_q.evaluation.v2_experiment import phase_by_future_bin
    phases = phase_by_future_bin(index,manifest,horizon=horizon,time_bin_ms=time_bin_ms)
    if phases.shape != truth.shape:
        raise AssertionError('Phase/target mismatch')
    rows=[]
    for model,pred in predictions.items():
        if pred.shape != truth.shape:
            raise ValueError('Prediction shape mismatch')
        for run_id, positions in index.groupby('run_id',sort=False).indices.items():
            pos=np.asarray(positions,int)
            for phase in sorted(np.unique(phases[pos])):
                mask=(phases[pos]==phase)
                rows.append(dict(model=model,run_id=run_id,phase=phase,
                    n_steps=int(mask.sum()),mae=float(np.abs(pred[pos]-truth[pos])[mask].mean())))
    return pd.DataFrame(rows)


def check_predictions(predictions: dict[str,np.ndarray], truth: np.ndarray, active_mask: np.ndarray) -> None:
    """Assert finite nonnegative count predictions and no scheduled-inactive estimates."""
    if active_mask.shape != truth.shape:
        raise ValueError('Active mask shape mismatch')
    for name,p in predictions.items():
        if p.shape != truth.shape or not np.isfinite(p).all():
            raise AssertionError(f'Invalid {name} outputs')
        if (p < -1e-8).any() or np.abs(p[active_mask<.5]).max(initial=0) > 1e-5:
            raise AssertionError(f'Nonphysical or inactive predictions from {name}')
