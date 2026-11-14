"""Paired, fresh-seed signaling-delay study; intentionally fixed before testing.

The same training seeds and scenario settings occur in the reference-only and
mixed-delay arms. Only the signaling-delay assignment changes. Each arm sees
exactly one run per training seed, avoiding extra-data confounds.
"""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
from simshift_q.data.expansion import _delay_token


def build_robustness_plan(base: dict, cfg: dict) -> tuple[list[dict], dict]:
    d = cfg['scenario_design']
    starts = [int(x) for x in d['request_start_ms']]
    ends = [int(x) for x in d['request_end_ms']]
    windows = [(s, e) for s in starts for e in ends if e - s >= int(d['min_request_duration_ms'])]
    memories = [int(x) for x in d['request_memory_size']]
    lengths = [float(x) for x in d['quantum_link_length_km']]
    train_delays = [float(x) for x in cfg['training_delays_ms']]
    test_delays = [float(x) for x in cfg['test_delays_ms']]
    reference = float(cfg['reference_delay_ms'])
    if not windows or not memories or not lengths:
        raise ValueError('No valid scenario settings')
    if len(train_delays) < 2 or reference not in train_delays or len(set(train_delays)) != len(train_delays):
        raise ValueError('Training delays need unique values including reference')
    if reference not in test_delays or len(set(test_delays)) != len(test_delays):
        raise ValueError('Test delays need unique values including reference')
    if set(train_delays) & (set(test_delays) - {reference}):
        raise ValueError('Nonreference test delays must be unseen during training')
    split_seeds = {}
    for key in ('train','validation','test'):
        group = cfg['splits'][key]
        seeds = list(range(int(group['first_seed']), int(group['first_seed']) + int(group['n_runs'])))
        if not seeds:
            raise ValueError(f'Empty split: {key}')
        split_seeds[key] = seeds
    if len(set(sum(split_seeds.values(), []))) != sum(map(len, split_seeds.values())):
        raise ValueError('Train/validation/test seeds overlap')
    specs, views = [], {'reference_only': {}, 'mixed_delay': {}}
    for split, seeds in split_seeds.items():
        for position, seed in enumerate(seeds):
            rng = np.random.default_rng(int(d['design_seed']) + seed)
            start, end = windows[int(rng.integers(len(windows)))]
            memory = memories[int(rng.integers(len(memories)))]
            length = lengths[int(rng.integers(len(lengths)))]
            mix = train_delays[position % len(train_delays)]
            delays = (sorted(set([reference, mix])) if split == 'train'
                      else ([reference] if split == 'validation' else test_delays))
            for delay in delays:
                simcfg = deepcopy(base)
                simcfg['experiment_name'] = f"{cfg['experiment_prefix']}_{split}_{_delay_token(delay)}"
                simcfg['random_seed'] = seed
                simcfg['simulation'].update({
                    'request_start_ms': start, 'request_end_ms': end,
                    'request_memory_size': memory, 'quantum_link_length_km': length,
                    'classical_delay_ms': float(delay),
                })
                run_id = f"{simcfg['experiment_name']}_seed{seed}"
                if split == 'train':
                    label = 'train_pool'
                elif split == 'test' and delay != reference:
                    label = 'shift_test'
                else:
                    label = split
                specs.append({
                    'run_id': run_id, 'seed': seed, 'scenario_id': f'{split}_seed{seed}',
                    'split': label, 'regime': 'reference' if delay == reference else 'shifted',
                    'classical_delay_ms': delay, 'request_start_ms': start,
                    'request_end_ms': end, 'request_memory_size': memory,
                    'quantum_link_length_km': length,
                    'coherence_time_s': float(simcfg['simulation']['coherence_time_s']),
                    'config': simcfg,
                })
                if split == 'train':
                    if delay == reference:
                        views['reference_only'][seed] = run_id
                    if delay == mix:
                        views['mixed_delay'][seed] = run_id
    audit_robustness_plan(specs, views, cfg)
    return specs, views


def audit_robustness_plan(specs: list[dict], views: dict, cfg: dict) -> None:
    if not specs:
        raise AssertionError('Empty experiment plan')
    df = pd.DataFrame([{k:v for k,v in s.items() if k != 'config'} for s in specs])
    if df['run_id'].duplicated().any():
        raise AssertionError('Duplicate run IDs')
    reference = float(cfg['reference_delay_ms'])
    train_seeds = set(df.loc[df['split']=='train_pool', 'seed'])
    val_seeds = set(df.loc[df['split']=='validation', 'seed'])
    test_seeds = set(df.loc[df['split'].isin(['test','shift_test']), 'seed'])
    if train_seeds & val_seeds or train_seeds & test_seeds or val_seeds & test_seeds:
        raise AssertionError('Independent seed splits overlap')
    if set(views) != {'reference_only','mixed_delay'}:
        raise AssertionError('Expected both training arms')
    for arm, mapping in views.items():
        if set(mapping) != train_seeds or len(mapping) != len(train_seeds):
            raise AssertionError(f'Training arm {arm} must contain exactly one run per seed')
        chosen = df.set_index('run_id').loc[list(mapping.values())]
        if not (chosen['split'] == 'train_pool').all():
            raise AssertionError('Test or validation data included in training')
        if arm == 'reference_only' and not (chosen['classical_delay_ms'] == reference).all():
            raise AssertionError('Reference-only arm contains shifted delays')
    if (df.loc[df['split']=='validation', 'classical_delay_ms'] != reference).any():
        raise AssertionError('Validation must be reference-delay for both arms')
    for seed, group in df.loc[df['split'].isin(['test','shift_test'])].groupby('seed'):
        if set(group['classical_delay_ms']) != set(float(x) for x in cfg['test_delays_ms']):
            raise AssertionError('Test scenario missing paired delays')
        for field in ('request_start_ms','request_end_ms','request_memory_size',
                      'quantum_link_length_km','coherence_time_s','scenario_id'):
            if group[field].nunique() != 1:
                raise AssertionError(f'Unmatched test scenario {seed}: {field}')


def arm_manifest(manifest: pd.DataFrame, views: dict, arm: str) -> pd.DataFrame:
    """Select one training run per seed, shared validation, and all fresh tests."""
    if arm not in views:
        raise KeyError(arm)
    included = set(views[arm].values())
    is_train = manifest['run_id'].isin(included)
    is_eval = manifest['split'].isin(['validation','test','shift_test'])
    out = manifest.loc[is_train | is_eval].copy()
    out.loc[is_train.loc[out.index], 'split'] = 'train'
    out.loc[is_train.loc[out.index], 'regime'] = 'training'
    if out['run_id'].duplicated().any() or (out['split'] == 'train').sum() != len(views[arm]):
        raise AssertionError('Invalid arm manifest')
    for key in ('train','validation','test','shift_test'):
        if out.loc[out['split']==key,'run_id'].empty:
            raise AssertionError(f'Missing split: {key}')
    return out.reset_index(drop=True)


def with_delay_feature(trace: pd.DataFrame, delay_ms: float) -> pd.DataFrame:
    result = trace.copy()
    result['classical_delay_ms_known'] = float(delay_ms)
    if not np.isfinite(result['classical_delay_ms_known']).all() or delay_ms <= 0:
        raise ValueError('Invalid known delay value')
    return result
