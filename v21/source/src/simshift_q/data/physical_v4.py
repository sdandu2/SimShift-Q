"""SeQUeNCe V4 plan with independent run groups and validation on each training delay."""

from __future__ import annotations
from copy import deepcopy
import numpy as np
import pandas as pd
from simshift_q.data.expansion import _delay_token


def build_physical_v4_plan(base: dict, config: dict) -> list[dict]:
    design = config['scenario_design']
    starts = list(map(int, design['request_start_ms']))
    ends = list(map(int, design['request_end_ms']))
    valid_windows = [(a, b) for a in starts for b in ends if b-a >= int(design['min_request_duration_ms'])]
    if not valid_windows:
        raise ValueError('No allowed request windows')
    trains = [float(x) for x in config['training_delays_ms']]
    vals = [float(x) for x in config['validation_delays_ms']]
    tests = [float(x) for x in config['test_delays_ms']]
    if not (len(trains) >= 2 and len(set(trains)) == len(trains) and set(vals) == set(trains)
            and 0.1 in trains and 0.1 in tests and len(set(tests)) == len(tests)
            and not (set(tests) - {0.1}) & set(trains)):
        raise ValueError('Train/validation delays must match, while shifted tests must be unseen')
    if any(x <= 0 for x in trains+vals+tests):
        raise ValueError('Delay must be positive')
    seeds_by_split = {}
    for split in ('train', 'validation', 'test'):
        s = config['splits'][split]
        seeds = list(range(int(s['first_seed']), int(s['first_seed']) + int(s['n_runs'])))
        if not seeds:
            raise ValueError(f'Empty split: {split}')
        seeds_by_split[split] = seeds
    if len(set(sum(seeds_by_split.values(), []))) != sum(map(len, seeds_by_split.values())):
        raise ValueError('Train/validation/test seeds overlap')
    memory = list(map(int, design['request_memory_size']))
    links = list(map(float, design['quantum_link_length_km']))
    specs = []
    for split, seeds in seeds_by_split.items():
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng(int(design['design_seed']) + seed)
            start, end = valid_windows[int(rng.integers(len(valid_windows)))]
            size = memory[int(rng.integers(len(memory)))]
            length = links[int(rng.integers(len(links)))]
            delays = [trains[i % len(trains)]] if split == 'train' else vals if split == 'validation' else tests
            for delay in delays:
                simcfg = deepcopy(base)
                simcfg['experiment_name'] = f"{config['experiment_prefix']}_{split}_{_delay_token(delay)}"
                simcfg['random_seed'] = seed
                simcfg['simulation'].update({
                    'request_start_ms': start, 'request_end_ms': end, 'request_memory_size': size,
                    'quantum_link_length_km': length, 'classical_delay_ms': delay,
                })
                name = f"{simcfg['experiment_name']}_seed{seed}"
                specs.append(dict(
                    run_id=name, scenario_id=f'{split}_seed{seed}', seed=seed,
                    split=('shift_test' if split == 'test' and delay != 0.1 else split),
                    regime=('reference' if delay == 0.1 else 'shifted'),
                    classical_delay_ms=delay, request_start_ms=start, request_end_ms=end,
                    request_memory_size=size, quantum_link_length_km=length,
                    coherence_time_s=float(simcfg['simulation']['coherence_time_s']), config=simcfg,
                ))
    audit_physical_v4_plan(specs, config)
    return specs


def audit_physical_v4_plan(specs: list[dict], cfg: dict) -> None:
    frame = pd.DataFrame([{k:v for k,v in x.items() if k!='config'} for x in specs])
    if frame.empty or frame.run_id.duplicated().any():
        raise AssertionError('Missing or duplicate runs')
    groups = {s: set(frame.loc[frame['split']==s, 'seed']) for s in ('train','validation','test','shift_test')}
    if groups['train'] & groups['validation'] or groups['train'] & groups['test'] or groups['validation'] & groups['test']:
        raise AssertionError('Seed leakage between train, validation, test')
    if groups['test'] != groups['shift_test']:
        raise AssertionError('Unpaired test seeds')
    train_counts=frame.loc[frame.split=='train','classical_delay_ms'].value_counts()
    if set(train_counts.index)!=set(map(float,cfg['training_delays_ms'])) or train_counts.max()-train_counts.min() > 1:
        raise AssertionError('Training conditions are not balanced in run count')
    for split, delays in (('validation',cfg['validation_delays_ms']),('test',cfg['test_delays_ms'])):
        subset=frame.loc[frame.seed.isin(groups[split])]
        for seed,grp in subset.groupby('seed'):
            if set(grp['classical_delay_ms']) != set(map(float,delays)):
                raise AssertionError(f'{split} seed {seed} missing paired conditions')
            for key in ('request_start_ms','request_end_ms','request_memory_size',
                        'quantum_link_length_km','coherence_time_s','scenario_id'):
                if grp[key].nunique()!=1:
                    raise AssertionError(f'{key} changes within matched {split} scenario')
