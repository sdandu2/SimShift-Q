"""Causal features and independent paired scenarios for horizon-level failure prediction."""
from __future__ import annotations

from copy import deepcopy
import numpy as np
import pandas as pd

from simshift_q.data.coherence_v9 import make_v9_specs


CONFIG_COLUMNS = ('delay_ms', 'log10_coherence_ms', 'request_memory_size',
                  'link_length_km', 'future_active_steps', 'time_to_start_ms',
                  'time_to_end_ms')
HISTORY_COLUMNS = CONFIG_COLUMNS + ('mean_last4', 'std_last8', 'last_deliveries',
                                     'active_fraction_last8', 'active_zero_streak')


def make_regime_test_specs(base: dict, v9_config: dict, cfg: dict, *, prohibited_seeds=()) -> list[dict]:
    """Match all conditions per seed, with seeds absent from existing experiments."""
    plan = deepcopy(v9_config)
    plan['experiment_prefix'] = cfg['experiment_prefix']
    plan['splits']['test'] = dict(first_seed=int(cfg['test']['first_seed']),
        n_scenarios=int(cfg['test']['n_scenarios']),
        signaling_delays_ms=list(cfg['test']['signaling_delays_ms']),
        coherence_times_s=list(cfg['test']['coherence_times_s']))
    all_specs = make_v9_specs(base, plan)
    result = [spec for spec in all_specs if spec['split'] == 'test']
    prohibited = set(map(int, prohibited_seeds))
    seeds = {int(s['seed']) for s in result}
    if not seeds or seeds & prohibited:
        raise AssertionError('Test seeds overlap previous training, validation, or test cohorts')
    if any(s['coherence_time_s'] <= 0 for s in result):
        raise ValueError('Coherence must be positive')
    return result


def zero_active_horizon_labels(y_count: np.ndarray, future: np.ndarray, *, min_active_steps: int = 2):
    """Label zero delivery only where the scheduled future has active exposure."""
    y_count = np.asarray(y_count, float)
    future = np.asarray(future, float)
    if y_count.ndim != 2 or future.shape[:2] != y_count.shape or future.shape[-1] < 1:
        raise ValueError('Forecast and future schedule shapes disagree')
    if not np.isfinite(y_count).all() or (y_count < -1e-6).any():
        raise ValueError('Forecast targets must be nonnegative and finite')
    active = future[:, :, 0] > 0.5
    eligible = active.sum(axis=1) >= min_active_steps
    label = ((np.maximum(y_count, 0) * active).sum(axis=1) <= 1e-8).astype(np.int64)
    return label, eligible


def _zero_streak(active: np.ndarray, count: np.ndarray) -> int:
    result = 0
    for a, n in zip(active[::-1], count[::-1]):
        if a < .5 or n > 1e-9:
            break
        result += 1
    return result


def causal_features(X: np.ndarray, F: np.ndarray, index: pd.DataFrame,
                    manifest: pd.DataFrame, scaler: dict, *, time_bin_ms: float = 5.0):
    """Return configuration-only and configuration-plus-history arrays.

    Only observations through forecast origin and future-known request schedule enter.
    No future delivery, zero-run label, or total-run throughput is used.
    """
    if X.ndim != 3 or F.ndim != 3 or len(index) != len(X) or F.shape[0] != len(X):
        raise ValueError('Window shapes disagree')
    required = ['run_id', 'classical_delay_ms', 'coherence_time_s',
                'request_memory_size', 'quantum_link_length_km',
                'request_start_ms', 'request_end_ms']
    aligned = index[['run_id','forecast_origin_bin']].merge(manifest[required],
        on='run_id', how='left', sort=False, validate='many_to_one')
    if aligned[required[1:]].isna().any().any() or manifest.run_id.duplicated().any():
        raise ValueError('Incomplete scenario metadata')
    columns = list(scaler['input_columns'])
    cnt = columns.index('new_delivered_pairs')
    active = columns.index('scheduled_request_active')
    count = X[:, :, cnt] * float(scaler['feature_std'][cnt]) + float(scaler['feature_mean'][cnt])
    history_active = X[:, :, active] * float(scaler['feature_std'][active]) + float(scaler['feature_mean'][active])
    count = np.maximum(count, 0)
    origin_time = aligned.forecast_origin_bin.to_numpy(float) * time_bin_ms
    future_actives = (F[:, :, 0] > .5).sum(axis=1).astype(float)
    config = np.column_stack([
        aligned.classical_delay_ms.to_numpy(float),
        np.log10(1000. * aligned.coherence_time_s.to_numpy(float)),
        aligned.request_memory_size.to_numpy(float),
        aligned.quantum_link_length_km.to_numpy(float),
        future_actives,
        (aligned.request_start_ms.to_numpy(float) - origin_time),
        (aligned.request_end_ms.to_numpy(float) - origin_time),
    ])
    history = np.column_stack([config, count[:, -4:].mean(axis=1),
        count[:, -8:].std(axis=1), count[:, -1],
        (history_active[:, -8:] > .5).mean(axis=1),
        np.array([_zero_streak(a, c) for a, c in zip(history_active, count)], dtype=float)])
    if not (np.isfinite(config).all() and np.isfinite(history).all()):
        raise ValueError('Nonfinite classifier features')
    return config.astype(np.float64), history.astype(np.float64)
