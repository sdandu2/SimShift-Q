"""Fresh, paired SeQUeNCe confirmation scenarios and frozen-scaler windows."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pandas as pd

from simshift_q.data.expansion import _delay_token
from simshift_q.data.preprocessing import window_one_run
from simshift_q.simulation.trace_export import validate_trace


def make_confirmation_specs(base: dict, design: dict, *, prohibited_seeds=()) -> list[dict]:
    """Generate NEW seeds and matched delay-only test conditions."""
    starts = [int(v) for v in design['request_start_ms']]
    ends = [int(v) for v in design['request_end_ms']]
    valid = [(start, end) for start in starts for end in ends if end - start >= int(design['min_request_duration_ms'])]
    memories = list(map(int, design['request_memory_size']))
    lengths = list(map(float, design['quantum_link_length_km']))
    delays = list(map(float, design['test_delays_ms']))
    n = int(design['n_scenarios']); start_seed = int(design['first_seed'])
    if not valid or not memories or not lengths or n < 2 or min(memories) < 1 or min(lengths) <= 0:
        raise ValueError('Invalid scenario choices')
    if len(set(delays)) != len(delays) or set(delays) != {0.1, 0.3, 0.5}:
        raise ValueError('Expected three distinct reference/interpolation/extrapolation delays')
    seeds = list(range(start_seed, start_seed + n))
    if set(seeds) & set(prohibited_seeds):
        raise ValueError('Fresh test seeds overlap existing dataset seeds')
    specs = []
    for seed in seeds:
        rng = np.random.default_rng(int(design['design_seed']) + seed)
        window = valid[int(rng.integers(len(valid)))]
        memory = memories[int(rng.integers(len(memories)))]
        link = lengths[int(rng.integers(len(lengths)))]
        for delay in delays:
            config = deepcopy(base)
            config['experiment_name'] = f"{design['experiment_prefix']}_test_{_delay_token(delay)}"
            config['random_seed'] = seed
            config['simulation'].update({
                'classical_delay_ms': delay, 'request_start_ms': window[0],
                'request_end_ms': window[1], 'request_memory_size': memory,
                'quantum_link_length_km': link,
            })
            run_id = f"{config['experiment_name']}_seed{seed}"
            specs.append(dict(run_id=run_id, seed=seed, scenario_id=f'confirmation_seed{seed}',
                split='test' if delay == 0.1 else 'shift_test',
                regime='reference' if delay == 0.1 else 'shifted',
                classical_delay_ms=delay, request_start_ms=window[0],
                request_end_ms=window[1], request_memory_size=memory,
                quantum_link_length_km=link,
                coherence_time_s=float(config['simulation']['coherence_time_s']),
                config=config))
    audit_confirmation_specs(specs, expected_delays=delays, expected_n=n)
    return specs


def audit_confirmation_specs(specs, *, expected_delays, expected_n):
    frame = pd.DataFrame([{k: v for k, v in spec.items() if k != 'config'} for spec in specs])
    if frame.empty or frame.run_id.duplicated().any() or frame.seed.nunique() != expected_n:
        raise AssertionError('Duplicate/missing confirmation scenarios')
    for seed, group in frame.groupby('seed'):
        if sorted(group.classical_delay_ms) != sorted(expected_delays):
            raise AssertionError(f'Missing paired delays: {seed}')
        for col in ('scenario_id','request_start_ms','request_end_ms','request_memory_size',
                    'quantum_link_length_km','coherence_time_s'):
            if group[col].nunique() != 1:
                raise AssertionError(f'Paired scenario parameter changed: {col}')


def make_frozen_test_windows(manifest: pd.DataFrame, root: Path, scaler: dict):
    """Use V4 train-only normalizer unchanged; never refit on confirmation tests."""
    if manifest.empty or manifest.run_id.duplicated().any() or (manifest.split == 'train').any():
        raise ValueError('Expected unique test-only run manifest')
    input_cols = list(scaler['input_columns'])
    xs, ys, indexes = [], [], []
    for record in manifest.itertuples(index=False):
        trace = pd.read_csv(Path(root) / record.raw_csv)
        validate_trace(trace, int(record.n_bins))
        if trace.run_id.nunique() != 1 or str(trace.run_id.iloc[0]) != str(record.run_id):
            raise AssertionError('Trace / manifest mismatch')
        x, y, index = window_one_run(trace, input_columns=input_cols,
            target_column=scaler['target_column'], lookback=int(scaler['lookback_bins']),
            horizon=int(scaler['horizon_bins']), stride=int(scaler['stride_bins']))
        for key in ('seed','split','regime','classical_delay_ms'):
            index[key] = getattr(record, key)
        xs.append(x); ys.append(y); indexes.append(index)
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    mean = np.asarray(scaler['feature_mean'], dtype=float)
    std = np.asarray(scaler['feature_std'], dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (std <= 0).any():
        raise AssertionError('Bad raw test values or saved normalizer')
    x = ((x - mean) / std).astype(np.float32)
    y = ((y - scaler['target_mean']) / scaler['target_std']).astype(np.float32)
    index = pd.concat(indexes, ignore_index=True)
    if not ((index['first_target_bin'] == index['forecast_origin_bin'] + 1) &
            (index['last_target_bin'] == index['forecast_origin_bin'] + int(scaler['horizon_bins']))).all():
        raise AssertionError('Non-chronological test windows')
    return x, y, index


def audit_schedule_zeros(manifest: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Check the simulator outcome supports zeroing bins outside the scheduled request."""
    rows = []
    for record in manifest.itertuples(index=False):
        trace = pd.read_csv(Path(root) / record.raw_csv)
        inactive = trace['scheduled_request_active'].to_numpy() < 0.5
        deliveries = trace['new_delivered_pairs'].to_numpy(dtype=float)
        rows.append(dict(run_id=record.run_id, seed=int(record.seed),
            classical_delay_ms=float(record.classical_delay_ms),
            inactive_bins=int(inactive.sum()),
            inactive_deliveries=float(deliveries[inactive].sum()),
            violating_bins=int(np.count_nonzero(deliveries[inactive] > 0))))
    return pd.DataFrame(rows)
