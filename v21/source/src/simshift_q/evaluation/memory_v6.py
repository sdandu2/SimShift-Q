"""Paired memory-lifetime shift scores; uncertainty clustered by scenario seed."""
from __future__ import annotations

import numpy as np
import pandas as pd


def attach_memory_conditions(run_scores: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    fields = manifest[['run_id', 'coherence_time_s']]
    if fields.run_id.duplicated().any():
        raise ValueError('Duplicate memory run IDs')
    result = run_scores.merge(fields, on='run_id', how='left', validate='many_to_one')
    if result.coherence_time_s.isna().any():
        raise ValueError('Missing memory condition for some score rows')
    return result


def paired_memory_skill(scores: pd.DataFrame) -> pd.DataFrame:
    keys = ['run_id', 'seed', 'classical_delay_ms', 'coherence_time_s']
    chosen = scores.loc[scores.model == 'selected_model', keys + ['mae', 'bias']].rename(
        columns={'mae':'model_mae', 'bias':'model_bias'})
    baseline = scores.loc[scores.model == 'schedule_gated_average', keys + ['mae', 'bias']].rename(
        columns={'mae':'baseline_mae', 'bias':'baseline_bias'})
    if chosen.duplicated(keys).any() or baseline.duplicated(keys).any():
        raise ValueError('Duplicate paired scores')
    paired = chosen.merge(baseline, on=keys, how='inner', validate='one_to_one')
    if len(paired) != len(chosen) or len(paired) != len(baseline):
        raise AssertionError('Model/baseline pairing failed')
    paired['improvement'] = paired.baseline_mae - paired.model_mae
    paired['skill'] = np.where(paired.baseline_mae > 0,
                               1 - paired.model_mae / paired.baseline_mae, np.nan)
    paired['win'] = paired.improvement > 0
    return paired


def memory_bootstrap(paired: pd.DataFrame, *, repetitions=2000, seed=31) -> pd.DataFrame:
    """Resample whole seeds, retaining matched delay/coherence cells together."""
    if repetitions < 100 or paired.seed.nunique() < 2:
        raise ValueError('Need >=2 independent scenarios and >=100 bootstrap draws')
    wide = paired.pivot(index='seed', columns=['classical_delay_ms','coherence_time_s'], values='improvement')
    if wide.isna().any().any() or len(wide.columns) != paired.groupby('seed').size().min():
        raise AssertionError('Missing paired memory-shift conditions')
    rng = np.random.default_rng(seed)
    array = wide.to_numpy(dtype=float)
    draws = array[rng.integers(0, len(array), size=(repetitions, len(array)))].mean(axis=1)
    rows = []
    for j, (delay, coherence) in enumerate(wide.columns):
        values=draws[:,j]
        original=array[:,j]
        rows.append(dict(classical_delay_ms=float(delay), coherence_time_s=float(coherence),
                         n_scenarios=len(array), mean_mae_improvement=float(original.mean()),
                         low_95=float(np.quantile(values, .025)),
                         high_95=float(np.quantile(values, .975)),
                         win_rate=float(np.mean(original > 0))))
    return pd.DataFrame(rows)


def paired_memory_degradation(paired: pd.DataFrame) -> pd.DataFrame:
    """Within each delay, compare model errors to each seed's 10s control."""
    keys=['seed','classical_delay_ms']
    ref=paired.loc[np.isclose(paired.coherence_time_s,10.0),keys+['model_mae','baseline_mae']]
    ref=ref.rename(columns={'model_mae':'ref_model_mae','baseline_mae':'ref_baseline_mae'})
    if ref.duplicated(keys).any(): raise ValueError('Duplicate reference coherence runs')
    result=paired.merge(ref,on=keys,how='left',validate='many_to_one')
    if result.ref_model_mae.isna().any():raise AssertionError('Missing reference condition')
    result['model_mae_change']=result.model_mae-result.ref_model_mae
    result['baseline_mae_change']=result.baseline_mae-result.ref_baseline_mae
    return result
