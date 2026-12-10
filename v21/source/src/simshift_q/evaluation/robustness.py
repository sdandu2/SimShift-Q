"""Run-level forecasting bias, scale-adjusted error, and paired-shift analysis."""

from __future__ import annotations
import numpy as np
import pandas as pd


def per_run_bias(actual: np.ndarray, prediction: np.ndarray, index: pd.DataFrame,
                 phase: np.ndarray | None = None) -> pd.DataFrame:
    if actual.shape != prediction.shape or len(actual) != len(index):
        raise ValueError('Prediction and index shapes differ')
    if phase is not None and phase.shape != actual.shape:
        raise ValueError('Phase shape mismatch')
    rows = []
    for run, loc in index.groupby('run_id', sort=False).indices.items():
        k = np.asarray(loc, dtype=int)
        row = index.iloc[k[0]]
        for label, mask in [('all', np.ones_like(actual[k], dtype=bool)),
                            ('steady_active', (phase[k] == 'steady_active') if phase is not None else np.zeros_like(actual[k],dtype=bool))]:
            if not mask.any():
                continue
            a, p = actual[k][mask].astype(float), prediction[k][mask].astype(float)
            mean_a = float(a.mean())
            rows.append({
                'run_id':run, 'seed':int(row['seed']), 'classical_delay_ms':float(row['classical_delay_ms']),
                'phase': label, 'n_window_predictions':len(a),
                'mae': float(np.mean(np.abs(p-a))), 'bias':float(np.mean(p-a)),
                'mean_actual':mean_a, 'mean_predicted':float(p.mean()),
                'relative_mae':float(np.mean(np.abs(p-a))/max(mean_a,1e-6)),
                'negative_pct':float(100*np.mean(p < 0)),
            })
    return pd.DataFrame(rows)


def paired_skill(scores: pd.DataFrame, reference_model: str = 'schedule_gated_average') -> pd.DataFrame:
    """Match models within an arm, run and phase, never count windows as replicates."""
    keys = ['arm','run_id','phase']
    baseline = scores.loc[scores['model']==reference_model, [*keys,'mae']].rename(columns={'mae':'baseline_mae'})
    if baseline.duplicated(keys).any():
        raise ValueError('Duplicate baseline records')
    result = scores.merge(baseline, on=keys, how='left', validate='many_to_one')
    if result['baseline_mae'].isna().any():
        raise ValueError('Baseline missing for a run')
    result['skill_vs_schedule_average'] = np.where(
        result['baseline_mae'] > 0, 1 - result['mae'] / result['baseline_mae'], np.nan)
    return result


def paired_delay_degradation(per_run: pd.DataFrame, reference_delay: float = 0.1) -> pd.DataFrame:
    """Compare errors for the SAME test seed and scenario at different delays."""
    keys = ['arm','model','seed','phase']
    ref = per_run.loc[np.isclose(per_run['classical_delay_ms'],reference_delay),
                      [*keys,'mae']].rename(columns={'mae':'reference_mae'})
    if ref.duplicated(keys).any():
        raise ValueError('Duplicate reference scenarios')
    paired = per_run.merge(ref, on=keys, how='left',validate='many_to_one')
    if paired['reference_mae'].isna().any():
        raise ValueError('Reference pair missing')
    paired['mae_change_vs_reference'] = paired['mae']-paired['reference_mae']
    return paired
