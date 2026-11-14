"""Validation-only locking and paired independent-run confirmation statistics."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def macro_validation_selection(scores: pd.DataFrame):
    """Pick the same model/policy across all delays by equal-delay mean of run MAEs."""
    cols = {'model', 'policy', 'run_id', 'classical_delay_ms', 'mae'}
    if not cols.issubset(scores.columns):
        raise ValueError('Missing score columns')
    if scores.duplicated(['model','policy','run_id']).any():
        raise ValueError('Non-unique run score')
    if not np.isfinite(scores.mae).all():
        raise ValueError('Nonfinite validation error')
    delays = sorted(scores.classical_delay_ms.unique())
    candidates = scores.groupby(['model','policy'])
    rows = []
    for (model,policy), df in candidates:
        if sorted(df.classical_delay_ms.unique()) != delays:
            raise AssertionError('Model/policy missing a validation delay')
        runs = df.groupby('classical_delay_ms').run_id.nunique()
        if len(set(runs.to_list())) != 1:
            raise AssertionError('Unbalanced validation run counts')
        means = df.groupby('classical_delay_ms').mae.mean()
        rows.append({'model':model, 'policy':policy, 'macro_mae':float(means.mean()),
            'max_delay_mae':float(means.max()), 'runs_per_delay':int(runs.iloc[0])})
    table = pd.DataFrame(rows).sort_values(['macro_mae','max_delay_mae','model','policy']).reset_index(drop=True)
    return table, table.iloc[0].to_dict()


def lock_selection(path: Path, payload: dict):
    """Write the immutable selection before test generation. Refuse any change later."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if path.exists():
        saved = path.read_text(encoding='utf-8')
        if saved != blob:
            raise FileExistsError('Selection lock differs from the frozen record; refusing to replace')
        return False
    with path.open('x', encoding='utf-8') as stream:
        stream.write(blob)
    return True


def paired_run_deltas(scores: pd.DataFrame, *, selected: str='selected_model', baseline: str='schedule_gated_average'):
    """Join per-run errors on run ID and report positive baseline-minus-model benefit."""
    keys=['run_id','seed','classical_delay_ms']
    a = scores.loc[scores.model==selected, [*keys,'mae','rmse','bias']].rename(columns={
        'mae':'model_mae','rmse':'model_rmse','bias':'model_bias'})
    b = scores.loc[scores.model==baseline, [*keys,'mae','rmse','bias']].rename(columns={
        'mae':'baseline_mae','rmse':'baseline_rmse','bias':'baseline_bias'})
    if a.duplicated(keys).any() or b.duplicated(keys).any() or len(a)!=len(b):
        raise ValueError('Unpaired/repeated run scores')
    df = a.merge(b, on=keys, how='inner', validate='one_to_one')
    if len(df)!=len(a):
        raise ValueError('Unmatched scenarios')
    df['mae_improvement'] = df.baseline_mae - df.model_mae
    df['skill'] = np.where(df.baseline_mae > 0, 1.-df.model_mae/df.baseline_mae, np.nan)
    df['model_wins'] = df.mae_improvement > 0
    return df


def clustered_intervals(deltas: pd.DataFrame, *, reps: int=2000, seed: int=31):
    """Resample scenario seeds as clusters, preserving all paired delays per seed."""
    if reps < 100 or deltas.empty:
        raise ValueError('Insufficient bootstrap repetitions / empty data')
    piv = deltas.pivot(index='seed', columns='classical_delay_ms', values='mae_improvement')
    if piv.isna().any().any() or len(piv) < 2:
        raise ValueError('Missing paired condition or insufficient independent scenarios')
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(piv), size=(reps, len(piv)))
    sampled = piv.to_numpy()[draw].mean(axis=1)
    rows = []
    for j, delay in enumerate(piv.columns):
        vals = sampled[:,j]
        rows.append({'classical_delay_ms':float(delay), 'runs':len(piv),
            'mean_mae_improvement':float(piv.iloc[:,j].mean()),
            'low_95':float(np.quantile(vals, .025)),
            'high_95':float(np.quantile(vals, .975)),
            'win_rate':float((piv.iloc[:,j] > 0).mean())})
    means = sampled.mean(axis=1)
    rows.append({'classical_delay_ms':'macro', 'runs':len(piv),
        'mean_mae_improvement':float(piv.mean(axis=1).mean()),
        'low_95':float(np.quantile(means,.025)),
        'high_95':float(np.quantile(means,.975)),
        'win_rate':float((piv.mean(axis=1)>0).mean())})
    return pd.DataFrame(rows)
